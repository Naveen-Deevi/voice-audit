"""Reproducible 100k-call scale, quality, calibration, and statistical monitoring benchmarks."""

from __future__ import annotations

import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from voice_audit.datagen.adversarial import build_adversarial_dataset
from voice_audit.datagen.generator import generate_dataset, iter_scale_calls
from voice_audit.ingest.queue import InMemoryWorkQueue, SqliteWorkQueue
from voice_audit.judge.stub import StubJudge
from voice_audit.ml.classifier import SOFT_RULES, Tier2Classifier
from voice_audit.monitoring.stats import (
    compute_calibration_ece,
    required_sample_size_for_miss_rate,
    wilson_confidence_interval,
)
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.policy.loader import load_policy
from voice_audit.store.sqlite_store import SQLiteStore


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def _bench_100k_workers(
    payloads: list[tuple[str, str]],
    policy_path: str,
    classifier: Tier2Classifier,
    *,
    workers: int,
    use_sqlite: bool,
) -> dict[str, float]:
    policy = load_policy(policy_path)
    judge = StubJudge(
        ambiguity_low=policy.defaults.ambiguity_low,
        ambiguity_high=policy.defaults.ambiguity_high,
    )
    auditor = CallAuditor(policy, classifier=classifier, judge=judge)

    with tempfile.TemporaryDirectory() as tmpdir:
        store: SQLiteStore | None = None
        if use_sqlite:
            store = SQLiteStore(Path(tmpdir) / f"bench_w{workers}.db")
            queue = SqliteWorkQueue(store, max_queue_depth=len(payloads) + 1000)
        else:
            queue = InMemoryWorkQueue(max_queue_depth=len(payloads) + 1000)

        t_enqueue_start = time.perf_counter()
        # Enqueue in chunks of 10k so SQLite transactions stay bounded
        chunk = 10_000
        for i in range(0, len(payloads), chunk):
            queue.enqueue_batch(payloads[i : i + chunk])
        enqueue_s = time.perf_counter() - t_enqueue_start

        t_drain_start = time.perf_counter()
        WorkerPool(queue, auditor, num_workers=workers, batch_size=64).drain()
        drain_s = time.perf_counter() - t_drain_start
        total_s = enqueue_s + drain_s

        lat_stats = (
            _percentiles(store.get_all_latencies_ms())
            if store is not None
            else {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
        )
        if store is not None:
            counts = store.get_counts()
            assert counts["total_verdicts"] == len(payloads)
            store.close()

        return {
            "workers": float(workers),
            "enqueue_s": round(enqueue_s, 3),
            "drain_s": round(drain_s, 3),
            "total_s": round(total_s, 3),
            "drain_cps": round(len(payloads) / drain_s, 1),
            "e2e_cps": round(len(payloads) / total_s, 1),
            **{f"lat_{k}_ms": v for k, v in lat_stats.items()},
        }


def main() -> None:
    policy_path = "configs/policy.yaml"
    policy = load_policy(policy_path)
    dev_calls = generate_dataset(1500, seed=101, bank="A", prefix="bench-dev")
    classifier = Tier2Classifier.train(dev_calls, seed=42)
    judge = StubJudge(
        ambiguity_low=policy.defaults.ambiguity_low,
        ambiguity_high=policy.defaults.ambiguity_high,
    )
    auditor = CallAuditor(policy, classifier=classifier, judge=judge)

    print("ENVIRONMENT:")
    print(f"  Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"  Processor: {platform.processor()} | Machine: {platform.machine()}")

    # 1. Held-out (2,000 calls, Bank B, seed=202) & Adversarial Quality + Per-Tier Latencies
    heldout = generate_dataset(2000, seed=202, bank="B", prefix="bench-held")
    t1_lats: list[float] = []
    t2_lats: list[float] = []
    t3_lats: list[float] = []
    e2e_lats: list[float] = []

    rule_ids = [r.id for r in policy.rules]
    tp = {r: 0 for r in rule_ids}
    fp = {r: 0 for r in rule_ids}
    fn = {r: 0 for r in rule_ids}
    tn = {r: 0 for r in rule_ids}

    held_verdicts = []
    for item in heldout:
        verdict = auditor.audit_transcript(item.transcript)
        held_verdicts.append(verdict)
        t1_lats.append(verdict.tier_latencies_ms["tier1"])
        t2_lats.append(verdict.tier_latencies_ms["tier2"])
        if verdict.judge_invoked:
            t3_lats.append(verdict.tier_latencies_ms["tier3"])
        e2e_lats.append(verdict.latency_ms)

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
            else:
                tn[rid] += 1

    print("\nPER-TIER SINGLE-CALL LATENCY (ms, 2,000 heldout calls):")
    print(f"  Tier 1 (Rules): {_percentiles(t1_lats)}")
    print(f"  Tier 2 (ML)   : {_percentiles(t2_lats)}")
    print(f"  Tier 3 (Stub) : {_percentiles(t3_lats)} (invoked={len(t3_lats)}/2000)")
    print(f"  End-to-End    : {_percentiles(e2e_lats)}")

    print("\nHELD-OUT BANK B QUALITY (N=2,000, seed=202):")
    for rid in rule_ids:
        prec = tp[rid] / max(1, tp[rid] + fp[rid])
        rec = tp[rid] / max(1, tp[rid] + fn[rid])
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rate, lo, hi = wilson_confidence_interval(tp[rid] + fp[rid], len(heldout))
        print(
            f"  {rid}: P={prec:.4f} R={rec:.4f} F1={f1:.4f} "
            f"(TP={tp[rid]} FP={fp[rid]} FN={fn[rid]} TN={tn[rid]}) "
            f"| Flagged={rate * 100:.2f}% 95%CI=[{lo * 100:.2f}%, {hi * 100:.2f}%]"
        )

    # Adversarial suite
    adv_cases = build_adversarial_dataset()
    adv_exact = 0
    for case in adv_cases:
        v = auditor.audit_transcript(case.transcript)
        if {viol.rule_id for viol in v.violations} == case.expected_rules:
            adv_exact += 1
    print(f"\nADVERSARIAL SUITE: {adv_exact}/{len(adv_cases)} exact multi-rule matches")

    # Tier-2 calibration reliability curve & ECE
    print("\nTIER-2 CALIBRATION (Held-out Bank B):")
    for rid in SOFT_RULES:
        y_true = [1 if rid in item.expected_rules else 0 for item in heldout]
        y_prob = [v.ml_scores.get(rid, 0.0) for v in held_verdicts]
        ece, curve = compute_calibration_ece(y_true, y_prob, n_bins=5)
        print(f"  {rid}: ECE={ece:.4f} | bins={curve}")

    # Sample-size calculator
    print("\nSTATISTICAL SAMPLE SIZE FOR PASS-SET AUDIT (95% confidence):")
    for miss_p in (0.01, 0.02, 0.05):
        for margin in (0.005, 0.01):
            n_req = required_sample_size_for_miss_rate(miss_p, margin)
            print(f"  expected_miss={miss_p:.1%}, margin=+/-{margin:.1%} -> n={n_req}")

    # 2. 100,000-call scale benchmark across 1, 4, 8 workers
    print("\nGENERATING 100,000 SCALE CALLS (seed=404)...")
    t_gen = time.perf_counter()
    scale_payloads = [
        (call.call_id, call.model_dump_json()) for call in iter_scale_calls(100_000, seed=404)
    ]
    print(f"Generated 100,000 JSON payloads in {time.perf_counter() - t_gen:.2f}s")

    print("\n100,000-CALL THROUGHPUT BENCHMARK (Durable SQLite WAL + Leased Workers):")
    for w in (1, 4, 8):
        res = _bench_100k_workers(
            scale_payloads, policy_path, classifier, workers=w, use_sqlite=True
        )
        print(f"  workers={w} (SQLite): {res}")

    print("\n100,000-CALL THROUGHPUT BENCHMARK (In-Memory WorkQueue, batch=64):")
    for w in (1, 4, 8):
        res = _bench_100k_workers(
            scale_payloads, policy_path, classifier, workers=w, use_sqlite=False
        )
        print(f"  workers={w} (InMem) : {res}")


if __name__ == "__main__":
    main()
