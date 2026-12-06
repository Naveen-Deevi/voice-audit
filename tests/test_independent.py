"""Tests running the independently authored 43-line (40 rule + 3 structural) evaluation set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from voice_audit.domain.models import AuditStatus, PolicyConfig
from voice_audit.ingest.queue import SqliteWorkQueue
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.store.sqlite_store import SQLiteStore

INDEPENDENT_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "independent" / "independent_calls.jsonl"
)


def test_independent_evaluation_set(tmp_path: Path, default_policy: PolicyConfig) -> None:
    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in INDEPENDENT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    auditor = CallAuditor(default_policy)
    store = SQLiteStore(tmp_path / "ind.db")
    queue = SqliteWorkQueue(store)

    tp = 0
    fp = 0
    fn = 0
    for rec in records:
        case_id = rec["case_id"]
        kind = rec.get("kind", "transcript")
        expected = set(rec.get("expected_rules", []))
        allow_any = set(rec.get("optional_rules", []))

        if kind == "structural_duplicate":
            payload_str = json.dumps(rec["payload"])
            cid = rec["payload"]["call_id"]
            assert queue.enqueue(cid, payload_str) is True
            assert queue.enqueue(cid, payload_str) is False
            WorkerPool(queue, auditor, num_workers=2).drain()
            assert store.get_verdict(cid) is not None
            continue

        if kind == "structural_quarantine":
            v = auditor.audit_raw(case_id, rec["raw_payload"])
            assert v.status == AuditStatus.ERROR_QUARANTINED
            continue

        v = auditor.audit_raw(case_id, json.dumps(rec["payload"]))
        if rec.get("expect_quarantine"):
            assert v.status == AuditStatus.ERROR_QUARANTINED
            continue

        pred = {viol.rule_id for viol in v.violations}
        tp += len(expected & pred)
        fp += len((pred - expected) - allow_any)
        fn += len(expected - pred)

    store.close()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    assert precision >= 0.95
    assert recall >= 0.75
