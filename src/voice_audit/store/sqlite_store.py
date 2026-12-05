"""Thread-safe SQLite WAL persistence for work queue, verdicts, violations, and metrics."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voice_audit.domain.models import AuditStatus, AuditVerdict, QueueFullError, Violation


@dataclass(frozen=True)
class WorkItemRow:
    """Claimed work item from the durable work table."""

    call_id: str
    payload_json: str
    attempts: int


class SQLiteStore:
    """SQLite WAL-mode store supporting idempotent verdicts and leased work recovery."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                self.db_path,
                timeout=30.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=10000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._local.conn = conn
            with self._conn_lock:
                self._connections.append(conn)
        return conn

    def close(self) -> None:
        """Close all opened thread-local SQLite connections."""
        with self._conn_lock:
            for conn in self._connections:
                conn.close()
            self._connections.clear()
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    def _init_schema(self) -> None:
        conn = self._get_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS work_items (
                call_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('PENDING', 'LEASED', 'DONE')),
                lease_owner TEXT,
                lease_expires_at REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                enqueued_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_work_status_lease
                ON work_items(status, lease_expires_at);

            CREATE TABLE IF NOT EXISTS verdicts (
                call_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                auditor_version TEXT NOT NULL,
                processed_at TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                quarantine_reason TEXT,
                sampled_for_review INTEGER NOT NULL DEFAULT 0,
                judge_invoked INTEGER NOT NULL DEFAULT 0,
                verdict_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_verdicts_status ON verdicts(status);
            CREATE INDEX IF NOT EXISTS idx_verdicts_processed ON verdicts(processed_at);

            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                turn_index INTEGER,
                evidence_span TEXT NOT NULL,
                confidence REAL NOT NULL,
                tier TEXT NOT NULL,
                explanation TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (call_id) REFERENCES verdicts(call_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_violations_filter
                ON violations(rule_id, severity, created_at);
            CREATE INDEX IF NOT EXISTS idx_violations_call ON violations(call_id);
            """
        )

    def _run_tx(self, fn: Any) -> Any:
        """Execute a callable inside a BEGIN IMMEDIATE transaction with lock retries."""
        conn = self._get_conn()
        for attempt in range(8):
            try:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    result = fn(conn)
                    conn.execute("COMMIT;")
                    return result
                except Exception:
                    conn.execute("ROLLBACK;")
                    raise
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < 7:
                    time.sleep(0.01 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("Unreachable SQLite transaction retry exhaustion")

    def enqueue_work(
        self,
        call_id: str,
        payload_json: str,
        *,
        max_queue_depth: int = 50_000,
    ) -> bool:
        """Idempotently enqueue a call payload; raises QueueFullError when bounded queue is full."""
        now_iso = datetime.now(timezone.utc).isoformat()

        def _tx(conn: sqlite3.Connection) -> bool:
            existing = conn.execute(
                "SELECT 1 FROM work_items WHERE call_id = ? "
                "UNION ALL SELECT 1 FROM verdicts WHERE call_id = ? LIMIT 1;",
                (call_id, call_id),
            ).fetchone()
            if existing is not None:
                return False

            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM work_items WHERE status IN ('PENDING', 'LEASED');"
            ).fetchone()
            active_count = int(row["cnt"]) if row is not None else 0
            if active_count >= max_queue_depth:
                raise QueueFullError(
                    f"Intake queue saturated ({active_count}/{max_queue_depth} active items)"
                )

            conn.execute(
                """
                INSERT INTO work_items (
                    call_id, payload_json, status, lease_owner, lease_expires_at,
                    attempts, enqueued_at, updated_at
                ) VALUES (?, ?, 'PENDING', NULL, NULL, 0, ?, ?);
                """,
                (call_id, payload_json, now_iso, now_iso),
            )
            return True

        return bool(self._run_tx(_tx))

    def enqueue_batch(
        self,
        items: list[tuple[str, str]],
        *,
        max_queue_depth: int = 50_000,
    ) -> tuple[int, int]:
        """Idempotently enqueue multiple items in one transaction. Returns (accepted, skipped)."""
        now_iso = datetime.now(timezone.utc).isoformat()

        def _tx(conn: sqlite3.Connection) -> tuple[int, int]:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM work_items WHERE status IN ('PENDING', 'LEASED');"
            ).fetchone()
            active_count = int(row["cnt"]) if row is not None else 0

            accepted = 0
            skipped = 0
            for call_id, payload_json in items:
                existing = conn.execute(
                    "SELECT 1 FROM work_items WHERE call_id = ? "
                    "UNION ALL SELECT 1 FROM verdicts WHERE call_id = ? LIMIT 1;",
                    (call_id, call_id),
                ).fetchone()
                if existing is not None:
                    skipped += 1
                    continue
                if active_count + accepted >= max_queue_depth:
                    raise QueueFullError(
                        f"Intake queue saturated at {max_queue_depth} active items"
                    )
                conn.execute(
                    """
                    INSERT INTO work_items (
                        call_id, payload_json, status, lease_owner, lease_expires_at,
                        attempts, enqueued_at, updated_at
                    ) VALUES (?, ?, 'PENDING', NULL, NULL, 0, ?, ?);
                    """,
                    (call_id, payload_json, now_iso, now_iso),
                )
                accepted += 1
            return accepted, skipped

        result: tuple[int, int] = self._run_tx(_tx)
        return result

    def claim_batch(
        self,
        worker_id: str,
        *,
        batch_size: int = 16,
        lease_seconds: float = 30.0,
        now_epoch: float | None = None,
    ) -> list[WorkItemRow]:
        """Atomically claim pending or lease-expired work items."""
        now_ts = time.monotonic() if now_epoch is None else now_epoch
        expires_ts = now_ts + lease_seconds
        now_iso = datetime.now(timezone.utc).isoformat()

        def _tx(conn: sqlite3.Connection) -> list[WorkItemRow]:
            rows = conn.execute(
                """
                SELECT call_id, payload_json, attempts
                FROM work_items
                WHERE status = 'PENDING'
                   OR (status = 'LEASED' AND lease_expires_at <= ?)
                ORDER BY enqueued_at ASC, call_id ASC
                LIMIT ?;
                """,
                (now_ts, batch_size),
            ).fetchall()
            if not rows:
                return []

            claimed: list[WorkItemRow] = []
            for row in rows:
                conn.execute(
                    """
                    UPDATE work_items
                    SET status = 'LEASED',
                        lease_owner = ?,
                        lease_expires_at = ?,
                        attempts = attempts + 1,
                        updated_at = ?
                    WHERE call_id = ?;
                    """,
                    (worker_id, expires_ts, now_iso, row["call_id"]),
                )
                claimed.append(
                    WorkItemRow(
                        call_id=str(row["call_id"]),
                        payload_json=str(row["payload_json"]),
                        attempts=int(row["attempts"]) + 1,
                    )
                )
            return claimed

        result: list[WorkItemRow] = self._run_tx(_tx)
        return result

    def complete_work_and_save_verdict(self, verdict: AuditVerdict) -> bool:
        """Atomically persist verdict (idempotently) and mark work item DONE.

        Returns True if a new verdict was inserted, False if call_id already had a verdict.
        """
        return self.complete_work_batch([verdict]) == 1

    def complete_work_batch(self, verdicts: list[AuditVerdict]) -> int:
        """Atomically persist a batch of verdicts and mark their work items DONE."""
        if not verdicts:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()

        def _tx(conn: sqlite3.Connection) -> int:
            inserted_count = 0
            for verdict in verdicts:
                created_at = verdict.processed_at.isoformat()
                cursor = conn.execute(
                    """
                    INSERT INTO verdicts (
                        call_id, status, policy_version, auditor_version, processed_at,
                        latency_ms, quarantine_reason, sampled_for_review,
                        judge_invoked, verdict_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(call_id) DO NOTHING;
                    """,
                    (
                        verdict.call_id,
                        verdict.status.value,
                        verdict.policy_version,
                        verdict.auditor_version,
                        created_at,
                        verdict.latency_ms,
                        verdict.quarantine_reason,
                        1 if verdict.sampled_for_review else 0,
                        1 if verdict.judge_invoked else 0,
                        verdict.model_dump_json(),
                    ),
                )
                if cursor.rowcount > 0:
                    inserted_count += 1
                    for viol in verdict.violations:
                        conn.execute(
                            """
                            INSERT INTO violations (
                                call_id, rule_id, severity, turn_index, evidence_span,
                                confidence, tier, explanation, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                viol.call_id,
                                viol.rule_id,
                                viol.severity.value,
                                viol.turn_index,
                                viol.evidence_span,
                                viol.confidence,
                                viol.tier.value,
                                viol.explanation,
                                created_at,
                            ),
                        )
                conn.execute(
                    """
                    UPDATE work_items
                    SET status = 'DONE',
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        updated_at = ?
                    WHERE call_id = ?;
                    """,
                    (now_iso, verdict.call_id),
                )
            return inserted_count

        return int(self._run_tx(_tx))

    def get_verdict(self, call_id: str) -> AuditVerdict | None:
        """Fetch persisted AuditVerdict by call_id."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT verdict_json FROM verdicts WHERE call_id = ?;", (call_id,)
        ).fetchone()
        if row is None:
            return None
        return AuditVerdict.model_validate_json(str(row["verdict_json"]))

    def list_verdicts(
        self,
        *,
        status: AuditStatus | None = None,
        limit: int = 200,
    ) -> list[AuditVerdict]:
        """List stored verdicts optionally filtered by status."""
        conn = self._get_conn()
        if status is not None:
            rows = conn.execute(
                "SELECT verdict_json FROM verdicts WHERE status = ? "
                "ORDER BY processed_at DESC, call_id ASC LIMIT ?;",
                (status.value, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT verdict_json FROM verdicts "
                "ORDER BY processed_at DESC, call_id ASC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [AuditVerdict.model_validate_json(str(r["verdict_json"])) for r in rows]

    def list_violations(
        self,
        *,
        rule_id: str | None = None,
        severity: str | None = None,
        since: str | None = None,
        limit: int = 200,
    ) -> list[Violation]:
        """Query violations filtered by rule_id, severity, and ISO timestamp since."""
        clauses: list[str] = []
        params: list[Any] = []
        if rule_id:
            clauses.append("rule_id = ?")
            params.append(rule_id)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT call_id, rule_id, severity, turn_index, evidence_span, "
            f"confidence, tier, explanation FROM violations {where} "
            f"ORDER BY id DESC LIMIT ?;"
        )
        params.append(limit)
        conn = self._get_conn()
        rows = conn.execute(sql, params).fetchall()
        return [
            Violation.model_validate(
                {
                    "call_id": r["call_id"],
                    "rule_id": r["rule_id"],
                    "severity": r["severity"],
                    "turn_index": r["turn_index"],
                    "evidence_span": r["evidence_span"],
                    "confidence": r["confidence"],
                    "tier": r["tier"],
                    "explanation": r["explanation"],
                }
            )
            for r in rows
        ]

    def get_counts(self) -> dict[str, int]:
        """Return exact work and verdict counts for conservation & dashboard metrics."""
        conn = self._get_conn()
        work_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM work_items GROUP BY status;"
        ).fetchall()
        work_counts = {str(r["status"]): int(r["cnt"]) for r in work_rows}

        verdict_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM verdicts GROUP BY status;"
        ).fetchall()
        verdict_counts = {str(r["status"]): int(r["cnt"]) for r in verdict_rows}

        total_ingested = sum(work_counts.values())
        passed = verdict_counts.get(AuditStatus.PASS.value, 0)
        flagged = verdict_counts.get(AuditStatus.FLAGGED.value, 0)
        needs_review = verdict_counts.get(AuditStatus.NEEDS_HUMAN_REVIEW.value, 0)
        quarantined = verdict_counts.get(AuditStatus.ERROR_QUARANTINED.value, 0)

        return {
            "ingested": total_ingested,
            "pending": work_counts.get("PENDING", 0),
            "leased": work_counts.get("LEASED", 0),
            "done": work_counts.get("DONE", 0),
            "passed": passed,
            "flagged": flagged,
            "needs_review": needs_review,
            "quarantined": quarantined,
            "total_verdicts": passed + flagged + needs_review + quarantined,
        }

    def get_rule_violation_counts(self) -> dict[str, int]:
        """Return distinct call counts flagged per rule_id."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT rule_id, COUNT(DISTINCT call_id) AS cnt FROM violations GROUP BY rule_id;"
        ).fetchall()
        return {str(r["rule_id"]): int(r["cnt"]) for r in rows}

    def get_all_latencies_ms(self) -> list[float]:
        """Return all recorded verdict latencies in milliseconds."""
        conn = self._get_conn()
        rows = conn.execute("SELECT latency_ms FROM verdicts;").fetchall()
        return [float(r["latency_ms"]) for r in rows]

    def get_all_ml_scores(self) -> list[float]:
        """Return max ML risk scores across verdicts for drift monitoring."""
        conn = self._get_conn()
        rows = conn.execute("SELECT verdict_json FROM verdicts;").fetchall()
        scores: list[float] = []
        for row in rows:
            data = json.loads(str(row["verdict_json"]))
            ml_map = data.get("ml_scores", {})
            if isinstance(ml_map, dict) and ml_map:
                scores.append(max(float(v) for v in ml_map.values()))
        return scores
