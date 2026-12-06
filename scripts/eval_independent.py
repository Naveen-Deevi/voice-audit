"""Evaluate the auditor on the independently authored 43-line (40 rule + 3 structural) set."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from voice_audit.domain.models import AuditStatus
from voice_audit.ingest.queue import SqliteWorkQueue
from voice_audit.ml.classifier import Tier2Classifier
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.policy.loader import load_policy
from voice_audit.store.sqlite_store import SQLiteStore


def main() -> None:
    policy = load_policy("configs/policy.yaml")
    model_path = Path("artifacts/tier2_model.pkl")
    clf = Tier2Classifier.load(model_path) if model_path.exists() else None
    auditor = CallAuditor(policy, classifier=clf)

    in_path = Path("data/independent/independent_calls.jsonl")
    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rule_ids = [f"R{i:02d}" for i in range(1, 11)]
    tp = {r: 0 for r in rule_ids}
    fp = {r: 0 for r in rule_ids}
    fn = {r: 0 for r in rule_ids}

    evaluated_rules_cases = 0
    exact_matches = 0
    misses: list[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteStore(Path(tmpdir) / "ind.db")
        queue = SqliteWorkQueue(store)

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
                v = store.get_verdict(cid)
                assert v is not None
                continue

            if kind == "structural_quarantine":
                payload_str = rec["raw_payload"]
                v = auditor.audit_raw(case_id, payload_str)
                assert v.status == AuditStatus.ERROR_QUARANTINED, f"{case_id} not quarantined"
                continue

            payload_str = json.dumps(rec["payload"])
            v = auditor.audit_raw(case_id, payload_str)
            if rec.get("expect_quarantine"):
                assert v.status == AuditStatus.ERROR_QUARANTINED, f"{case_id} expected quarantine"
                continue

            evaluated_rules_cases += 1
            pred = {viol.rule_id for viol in v.violations}
            effective_pred = pred - (allow_any - expected)
            if effective_pred == expected:
                exact_matches += 1
            else:
                misses.append(
                    f"  {case_id}: expected={sorted(expected)} pred={sorted(pred)} "
                    f"status={v.status.value} ({rec.get('note', '')})"
                )

            for rid in rule_ids:
                in_exp = rid in expected
                in_pred = rid in pred
                if in_exp and in_pred:
                    tp[rid] += 1
                elif not in_exp and in_pred and rid not in allow_any:
                    fp[rid] += 1
                elif in_exp and not in_pred:
                    fn[rid] += 1

        store.close()
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p = total_tp / max(1, total_tp + total_fp)
    micro_r = total_tp / max(1, total_tp + total_fn)
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    print(
        f"INDEPENDENT SET: {evaluated_rules_cases} rule cases | "
        f"exact={exact_matches}/{evaluated_rules_cases}"
    )
    print(f"Micro P={micro_p:.3f} R={micro_r:.3f} F1={micro_f1:.3f} "
          f"(TP={total_tp} FP={total_fp} FN={total_fn})")
    for rid in rule_ids:
        if tp[rid] + fp[rid] + fn[rid] > 0:
            p = tp[rid] / max(1, tp[rid] + fp[rid])
            r = tp[rid] / max(1, tp[rid] + fn[rid])
            print(f"  {rid}: P={p:.3f} R={r:.3f} (TP={tp[rid]} FP={fp[rid]} FN={fn[rid]})")
    if misses:
        print("MISMATCHES:")
        for m in misses:
            print(m)


if __name__ == "__main__":
    main()
