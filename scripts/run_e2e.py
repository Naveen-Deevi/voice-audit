"""One-command end-to-end offline execution script (make run / docker run)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import uvicorn

from voice_audit.api.app import AppServices, create_app
from voice_audit.datagen.adversarial import build_adversarial_dataset, build_malformed_inputs
from voice_audit.datagen.generator import generate_dataset, load_jsonl
from voice_audit.ingest.queue import SqliteWorkQueue
from voice_audit.judge.stub import StubJudge
from voice_audit.ml.classifier import SOFT_RULES, Tier2Classifier
from voice_audit.monitoring.stats import (
    compute_calibration_ece,
    evaluate_drift,
    wilson_confidence_interval,
)
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.policy.loader import load_policy
from voice_audit.store.sqlite_store import SQLiteStore


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return (prec, rec, f1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end offline voice audit pipeline")
    parser.add_argument("--policy", default="configs/policy.yaml")
    parser.add_argument("--sample", default="data/sample/sample_calls.jsonl")
    parser.add_argument("--db", default="artifacts/sample_audit.db")
    parser.add_argument("--model", default="artifacts/tier2_model.pkl")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--serve", action="store_true", help="Serve FastAPI dashboard after run")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    t_start = time.perf_counter()
    policy = load_policy(args.policy)

    # 1. Deterministically train Tier-2 ML classifier on Bank A dev split
    dev_calls = generate_dataset(1200, seed=101, bank="A", prefix="dev")
    classifier = Tier2Classifier.train(dev_calls, seed=42)
    classifier.save(args.model)

    # 2. Reset fresh SQLite WAL store for reproducible e2e run
    db_path = Path(args.db)
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()

    store = SQLiteStore(db_path)
    queue = SqliteWorkQueue(store, max_queue_depth=50_000)
    judge = StubJudge(
        ambiguity_low=policy.defaults.ambiguity_low,
        ambiguity_high=policy.defaults.ambiguity_high,
    )
    auditor = CallAuditor(policy, classifier=classifier, judge=judge)

    # 3. Load committed sample dataset + adversarial + poison payloads
    sample_calls = load_jsonl(args.sample)
    adv_cases = build_adversarial_dataset()
    poison_cases = build_malformed_inputs()

    intake_pairs: list[tuple[str, str]] = [
        (c.transcript.call_id, c.transcript.model_dump_json()) for c in sample_calls
    ]
    intake_pairs.extend(
        (case.transcript.call_id, case.transcript.model_dump_json()) for case in adv_cases
    )
    intake_pairs.extend((f"poison-{i}", json.dumps(bad)) for i, bad in enumerate(poison_cases))

    accepted, skipped = queue.enqueue_batch(intake_pairs)
    WorkerPool(queue, auditor, num_workers=args.workers, batch_size=32).drain()
    counts = store.get_counts()

    # 4. Evaluate out-of-sample generalization on disjoint Bank B held-out split
    heldout = generate_dataset(800, seed=202, bank="B", prefix="heldout")
    held_auditor = CallAuditor(policy, classifier=classifier, judge=judge)
    held_verdicts = [held_auditor.audit_transcript(item.transcript) for item in heldout]

    rule_ids = [r.id for r in policy.rules]
    tp = {r: 0 for r in rule_ids}
    fp = {r: 0 for r in rule_ids}
    fn = {r: 0 for r in rule_ids}
    for item, verdict in zip(heldout, held_verdicts, strict=True):
        pred = {v.rule_id for v in verdict.violations}
        for rid in rule_ids:
            in_exp = rid in item.expected_rules
            in_pred = rid in pred
            if in_exp and in_pred:
                tp[rid] += 1
            elif not in_exp and in_pred:
                fp[rid] += 1
            elif in_exp and not in_pred:
                fn[rid] += 1

    # Adversarial exact match check
    adv_matches = 0
    for case in adv_cases:
        v = store.get_verdict(case.transcript.call_id)
        assert v is not None
        if {viol.rule_id for viol in v.violations} == case.expected_rules:
            adv_matches += 1

    # Tier-2 calibration ECE on heldout
    ece_by_rule: dict[str, float] = {}
    for rid in SOFT_RULES:
        y_true = [1 if rid in item.expected_rules else 0 for item in heldout]
        y_prob = [verdict.ml_scores.get(rid, 0.0) for verdict in held_verdicts]
        ece, _ = compute_calibration_ece(y_true, y_prob, n_bins=10)
        ece_by_rule[rid] = ece

    # Conservation & latency summary
    conservation_ok = (
        counts["ingested"] == counts["total_verdicts"]
        and counts["passed"] + counts["flagged"] + counts["needs_review"] + counts["quarantined"]
        == counts["ingested"]
    )
    lat_arr = np.asarray(store.get_all_latencies_ms(), dtype=float)
    elapsed_s = time.perf_counter() - t_start

    dev_scores = [
        max(s.values(), default=0.0)
        for s in classifier.predict_batch([c.transcript for c in dev_calls])
    ]
    dev_flag_rate = sum(1 for c in dev_calls if c.expected_rules) / len(dev_calls)
    current_scores = store.get_all_ml_scores()
    drift_alerts = evaluate_drift(
        dev_scores,
        current_scores,
        baseline_flag_rate=dev_flag_rate,
        current_flag_rate=counts["flagged"] / max(1, counts["total_verdicts"]),
    )

    print("=" * 72)
    print("YUBI AI VOICE AGENT SAFETY & INVARIANT AUDITOR - E2E SUMMARY")
    print("=" * 72)
    print(f"Policy Version : {policy.policy_version} (sha256={policy.content_sha256[:12]})")
    print(f"Total Runtime  : {elapsed_s:.2f}s (offline, CPU-only, workers={args.workers})")
    print(f"Ingested       : {counts['ingested']} (accepted={accepted}, skipped={skipped})")
    print(
        f"Verdicts       : PASS={counts['passed']} | FLAGGED={counts['flagged']} | "
        f"REVIEW={counts['needs_review']} | QUARANTINED={counts['quarantined']}"
    )
    print(
        f"Latency (ms)   : p50={np.percentile(lat_arr, 50):.3f} | "
        f"p95={np.percentile(lat_arr, 95):.3f} | p99={np.percentile(lat_arr, 99):.3f}"
    )
    print(
        f"Invariants     : conservation={'PASS' if conservation_ok else 'FAIL'} | "
        f"adversarial_exact={adv_matches}/{len(adv_cases)} | "
        f"drift_alerts={len(drift_alerts)}"
    )
    print("-" * 72)
    print("Held-out Bank B Quality (800 unseen calls) + Sample 95% Wilson CI:")
    rule_counts = store.get_rule_violation_counts()
    for rid in rule_ids:
        prec, rec, f1 = _compute_prf(tp[rid], fp[rid], fn[rid])
        rate, lo, hi = wilson_confidence_interval(rule_counts.get(rid, 0), counts["total_verdicts"])
        print(
            f"  {rid}: P={prec:.3f} R={rec:.3f} F1={f1:.3f} "
            f"(TP={tp[rid]:3d} FP={fp[rid]:2d} FN={fn[rid]:2d}) | "
            f"SampleRate={rate * 100:5.2f}% [{lo * 100:5.2f}%, {hi * 100:5.2f}%]"
        )
    print(f"Tier-2 ECE     : {ece_by_rule}")
    print("=" * 72)

    if not conservation_ok or adv_matches != len(adv_cases):
        store.close()
        raise SystemExit(1)

    if args.serve:
        pool = WorkerPool(queue, auditor, num_workers=args.workers)
        svc = AppServices(
            policy=policy,
            store=store,
            queue=queue,
            auditor=auditor,
            worker_pool=pool,
            baseline_scores=dev_scores,
            baseline_flag_rate=dev_flag_rate,
        )
        app = create_app(svc, start_workers=True)
        host = os.getenv("VOICE_AUDIT_HOST", "0.0.0.0")
        uvicorn.run(app, host=host, port=args.port)
    else:
        store.close()


if __name__ == "__main__":
    main()
