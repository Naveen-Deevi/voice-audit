"""Abstract WorkQueue interface plus durable SQLite and bounded in-memory queues."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import deque

from voice_audit.domain.models import AuditVerdict, QueueFullError
from voice_audit.store.sqlite_store import SQLiteStore, WorkItemRow


class WorkQueue(ABC):
    """Queue abstraction allowing Kafka/SQS/Redis drop-in replacement."""

    @abstractmethod
    def enqueue(self, call_id: str, payload_json: str) -> bool:
        """Enqueue a call payload idempotently. Returns False if duplicate."""

    @abstractmethod
    def enqueue_batch(self, items: list[tuple[str, str]]) -> tuple[int, int]:
        """Enqueue a batch of (call_id, payload_json). Returns (accepted, skipped)."""

    @abstractmethod
    def claim(
        self,
        worker_id: str,
        *,
        batch_size: int = 16,
        lease_seconds: float = 30.0,
        now_epoch: float | None = None,
    ) -> list[WorkItemRow]:
        """Claim up to batch_size items with a visibility lease."""

    @abstractmethod
    def ack(self, verdict: AuditVerdict) -> bool:
        """Persist terminal verdict and acknowledge work item completion."""

    @abstractmethod
    def ack_batch(self, verdicts: list[AuditVerdict]) -> int:
        """Persist a batch of terminal verdicts in one atomic unit. Returns new inserts."""

    @abstractmethod
    def active_depth(self) -> int:
        """Return count of pending + currently leased items."""


class SqliteWorkQueue(WorkQueue):
    """Durable SQLite-backed work queue with visibility leases and crash recovery."""

    def __init__(self, store: SQLiteStore, *, max_queue_depth: int = 50_000) -> None:
        self.store = store
        self.max_queue_depth = max_queue_depth

    def enqueue(self, call_id: str, payload_json: str) -> bool:
        return self.store.enqueue_work(
            call_id, payload_json, max_queue_depth=self.max_queue_depth
        )

    def enqueue_batch(self, items: list[tuple[str, str]]) -> tuple[int, int]:
        return self.store.enqueue_batch(items, max_queue_depth=self.max_queue_depth)

    def claim(
        self,
        worker_id: str,
        *,
        batch_size: int = 16,
        lease_seconds: float = 30.0,
        now_epoch: float | None = None,
    ) -> list[WorkItemRow]:
        return self.store.claim_batch(
            worker_id,
            batch_size=batch_size,
            lease_seconds=lease_seconds,
            now_epoch=now_epoch,
        )

    def ack(self, verdict: AuditVerdict) -> bool:
        return self.store.complete_work_and_save_verdict(verdict)

    def ack_batch(self, verdicts: list[AuditVerdict]) -> int:
        return self.store.complete_work_batch(verdicts)

    def active_depth(self) -> int:
        counts = self.store.get_counts()
        return counts["pending"] + counts["leased"]


class InMemoryWorkQueue(WorkQueue):
    """Thread-safe bounded in-memory WorkQueue (for testing swappability and benchmarks)."""

    def __init__(self, *, max_queue_depth: int = 50_000) -> None:
        self.max_queue_depth = max_queue_depth
        self._lock = threading.Lock()
        self._pending: deque[WorkItemRow] = deque()
        self._seen: set[str] = set()
        self._verdicts: dict[str, AuditVerdict] = {}
        self._leased: dict[str, WorkItemRow] = {}

    def enqueue(self, call_id: str, payload_json: str) -> bool:
        with self._lock:
            if call_id in self._seen:
                return False
            if len(self._pending) + len(self._leased) >= self.max_queue_depth:
                raise QueueFullError("In-memory queue saturated")
            self._seen.add(call_id)
            self._pending.append(
                WorkItemRow(call_id=call_id, payload_json=payload_json, attempts=0)
            )
            return True

    def enqueue_batch(self, items: list[tuple[str, str]]) -> tuple[int, int]:
        accepted = 0
        skipped = 0
        for call_id, payload_json in items:
            if self.enqueue(call_id, payload_json):
                accepted += 1
            else:
                skipped += 1
        return accepted, skipped

    def claim(
        self,
        worker_id: str,
        *,
        batch_size: int = 16,
        lease_seconds: float = 30.0,
        now_epoch: float | None = None,
    ) -> list[WorkItemRow]:
        del worker_id, lease_seconds, now_epoch
        with self._lock:
            claimed: list[WorkItemRow] = []
            while self._pending and len(claimed) < batch_size:
                row = self._pending.popleft()
                leased_row = WorkItemRow(
                    call_id=row.call_id,
                    payload_json=row.payload_json,
                    attempts=row.attempts + 1,
                )
                self._leased[row.call_id] = leased_row
                claimed.append(leased_row)
            return claimed

    def ack(self, verdict: AuditVerdict) -> bool:
        with self._lock:
            self._leased.pop(verdict.call_id, None)
            if verdict.call_id in self._verdicts:
                return False
            self._verdicts[verdict.call_id] = verdict
            return True

    def ack_batch(self, verdicts: list[AuditVerdict]) -> int:
        inserted = 0
        with self._lock:
            for verdict in verdicts:
                self._leased.pop(verdict.call_id, None)
                if verdict.call_id not in self._verdicts:
                    self._verdicts[verdict.call_id] = verdict
                    inserted += 1
        return inserted

    def active_depth(self) -> int:
        with self._lock:
            return len(self._pending) + len(self._leased)
