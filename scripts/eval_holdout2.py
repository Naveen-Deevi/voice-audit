"""Evaluate the auditor on the frozen AI-drafted holdout2 set (40 calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from voice_audit.domain.models import CallTranscript
from voice_audit.ml.classifier import Tier2Classifier
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.policy.loader import load_policy


def main() -> None:
    policy = load_policy("configs/policy.yaml")
    model_path = Path("artifacts/tier2_model.pkl")
    clf = Tier2Classifier.load(model_path) if model_path.exists() else None
    auditor = CallAuditor(policy, classifier=clf)

    in_path = Path("data/holdout2/holdout2_calls.jsonl")
    records: list[dict[str, Any]] = []
    for line in in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "transcript" in obj:
            records.append(obj)

    rule_ids = [f"R{i:02d}" for i in range(1, 11)]
    tp = {r: 0 for r in rule_ids}
    fp = {r: 0 for r in rule_ids}
    fn = {r: 0 for r in rule_ids}

    exact = 0
    mismatches: list[str] = []

    for rec in records:
        call = CallTranscript.model_validate(rec["transcript"])
        expected = set(rec.get("expected_rules", []))
        verdict = auditor.audit_transcript(call)
        pred = {v.rule_id for v in verdict.violations}
        if pred == expected:
            exact += 1
        else:
            mismatches.append(
                f"  {call.call_id} ({rec.get('scenario_tag', '')}): "
                f"expected={sorted(expected)} pred={sorted(pred)}"
            )
        for rid in rule_ids:
            in_exp = rid in expected
            in_pred = rid in pred
            if in_exp and in_pred:
                tp[rid] += 1
            elif not in_exp and in_pred:
                fp[rid] += 1
            elif in_exp and not in_pred:
                fn[rid] += 1

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p = total_tp / max(1, total_tp + total_fp)
    micro_r = total_tp / max(1, total_tp + total_fn)
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    print(f"HOLDOUT2 (N={len(records)}): exact={exact}/{len(records)}")
    print(
        f"Micro P={micro_p:.3f} R={micro_r:.3f} F1={micro_f1:.3f} "
        f"(TP={total_tp} FP={total_fp} FN={total_fn})"
    )
    for rid in rule_ids:
        p = tp[rid] / max(1, tp[rid] + fp[rid])
        r = tp[rid] / max(1, tp[rid] + fn[rid])
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        print(
            f"  {rid}: P={p:.3f} R={r:.3f} F1={f1:.3f} "
            f"(TP={tp[rid]} FP={fp[rid]} FN={fn[rid]})"
        )
    if mismatches:
        print("MISMATCHES:")
        for m in mismatches:
            print(m)


if __name__ == "__main__":
    main()
