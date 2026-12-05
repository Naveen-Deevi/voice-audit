"""Automated verification of all 7 core system invariants."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from voice_audit.datagen.adversarial import build_malformed_inputs
from voice_audit.datagen.generator import generate_dataset
from voice_audit.domain.models import (
    AuditStatus,
    AuditVerdict,
    CallTranscript,
    PolicyConfig,
    Violation,
)
from voice_audit.ingest.queue import SqliteWorkQueue
from voice_audit.judge.base import Judge, JudgeResult
from voice_audit.ml.classifier import Tier2Classifier
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.policy.loader import load_policy_from_dict
from voice_audit.store.sqlite_store import SQLiteStore


def _canonical_verdict_map(verdicts: list[AuditVerdict]) -> dict[str, dict[str, Any]]:
    """Strip wall-clock timestamp and timing jitter for deterministic comparison."""
    out: dict[str, dict[str, Any]] = {}
    for v in verdicts:
        dumped = v.model_dump(mode="json")
        dumped.pop("processed_at", None)
        dumped.pop("latency_ms", None)
        dumped.pop("tier_latencies_ms", None)
        out[v.call_id] = dumped
    return out


def test_invariant_1_exactly_once(tmp_path: Path, default_policy: PolicyConfig) -> None:
    """Invariant 1: Duplicate submissions and concurrent workers yield exactly 1 verdict/call."""
    store = SQLiteStore(tmp_path / "inv1.db")
    queue = SqliteWorkQueue(store, max_queue_depth=5000)
    auditor = CallAuditor(default_policy)

    calls = generate_dataset(60, seed=101, bank="A", prefix="inv1")
    # Submit every call twice concurrently from 4 threads
    pairs = [(c.transcript.call_id, c.transcript.model_dump_json()) for c in calls]

    def submit_all() -> None:
        for cid, payload in pairs:
            queue.enqueue(cid, payload)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(submit_all) for _ in range(4)]
        for f in futs:
            f.result()

    # Re-enqueue batch after already queued
    accepted, skipped = queue.enqueue_batch(pairs)
    assert accepted == 0
    assert skipped == len(calls)

    WorkerPool(queue, auditor, num_workers=4, batch_size=8).drain()
    counts = store.get_counts()
    assert counts["ingested"] == len(calls)
    assert counts["total_verdicts"] == len(calls)

    # Re-delivery after completion must remain idempotent
    assert queue.enqueue(pairs[0][0], pairs[0][1]) is False
    assert store.get_counts()["total_verdicts"] == len(calls)
    store.close()


def test_invariant_2_conservation_no_silent_drops(
    tmp_path: Path, default_policy: PolicyConfig
) -> None:
    """Invariant 2: ingested == passed + flagged + needs_review + quarantined."""
    store = SQLiteStore(tmp_path / "inv2.db")
    queue = SqliteWorkQueue(store, max_queue_depth=5000)
    dev_calls = generate_dataset(100, seed=101, bank="A", prefix="inv2-dev")
    clf = Tier2Classifier.train(dev_calls, seed=42)
    auditor = CallAuditor(default_policy, classifier=clf)

    valid_calls = generate_dataset(80, seed=303, bank="A", prefix="inv2")
    for c in valid_calls:
        queue.enqueue(c.transcript.call_id, c.transcript.model_dump_json())

    malformed = build_malformed_inputs()
    for idx, bad in enumerate(malformed):
        queue.enqueue(f"poison-{idx}", json.dumps(bad))
    # Also inject completely invalid non-JSON text
    queue.enqueue("poison-raw-text", "{not valid json!!!")

    WorkerPool(queue, auditor, num_workers=4, batch_size=10).drain()
    counts = store.get_counts()
    expected_total = len(valid_calls) + len(malformed) + 1
    assert counts["ingested"] == expected_total
    assert counts["total_verdicts"] == expected_total
    assert (
        counts["passed"] + counts["flagged"] + counts["needs_review"] + counts["quarantined"]
        == counts["ingested"]
    )
    assert counts["quarantined"] == len(malformed) + 1
    store.close()


@pytest.mark.parametrize("worker_count", [1, 4, 8])
def test_invariant_3_determinism_replay(
    tmp_path: Path, default_policy: PolicyConfig, worker_count: int
) -> None:
    """Invariant 3: Same input + policy gives identical verdicts across runs and worker counts."""
    calls = generate_dataset(80, seed=101, bank="A", prefix="inv3")
    clf = Tier2Classifier.train(calls, seed=42)

    def run_once(db_name: str, workers: int) -> dict[str, dict[str, Any]]:
        store = SQLiteStore(tmp_path / db_name)
        queue = SqliteWorkQueue(store)
        auditor = CallAuditor(default_policy, classifier=clf)
        queue.enqueue_batch([(c.transcript.call_id, c.transcript.model_dump_json()) for c in calls])
        WorkerPool(queue, auditor, num_workers=workers, batch_size=8).drain()
        res = _canonical_verdict_map(store.list_verdicts(limit=500))
        store.close()
        return res

    baseline = run_once("base.db", 1)
    actual = run_once(f"w{worker_count}.db", worker_count)
    assert actual == baseline


def test_invariant_4_crash_resume_equivalence(
    tmp_path: Path, default_policy: PolicyConfig
) -> None:
    """Invariant 4: Killed workers mid-batch leave leased items that resume to identical state."""
    calls = generate_dataset(80, seed=101, bank="A", prefix="inv4")
    pairs = [(c.transcript.call_id, c.transcript.model_dump_json()) for c in calls]

    # Clean reference run
    clean_store = SQLiteStore(tmp_path / "clean.db")
    clean_queue = SqliteWorkQueue(clean_store)
    clean_queue.enqueue_batch(pairs)
    WorkerPool(clean_queue, CallAuditor(default_policy), num_workers=2, batch_size=8).drain()
    expected = _canonical_verdict_map(clean_store.list_verdicts(limit=500))
    clean_store.close()

    # Simulated crash run: worker-crashed claims 25 items with short 0.05s lease and never acks
    crash_store = SQLiteStore(tmp_path / "crash.db")
    crash_queue = SqliteWorkQueue(crash_store)
    crash_queue.enqueue_batch(pairs)

    now = time.monotonic()
    orphaned = crash_queue.claim("crashed-worker", batch_size=25, lease_seconds=0.05, now_epoch=now)
    assert len(orphaned) == 25
    # Partial progress by another worker on non-leased items
    partial = crash_queue.claim("live-worker", batch_size=15, lease_seconds=5.0, now_epoch=now)
    auditor = CallAuditor(default_policy)
    for row in partial:
        crash_queue.ack(auditor.audit_raw(row.call_id, row.payload_json))

    # Wait for crashed worker's lease to expire, then resume pool
    time.sleep(0.08)
    WorkerPool(crash_queue, auditor, num_workers=4, batch_size=8, lease_seconds=5.0).drain()
    resumed = _canonical_verdict_map(crash_store.list_verdicts(limit=500))
    assert resumed == expected
    crash_store.close()


def test_invariant_5_critical_rule_recall_floor(default_policy: PolicyConfig) -> None:
    """Invariant 5: Recall on critical rules (R01-R04) >= 0.95 on disjoint held-out set."""
    heldout = generate_dataset(600, seed=202, bank="B", prefix="inv5-held")
    auditor = CallAuditor(default_policy)

    tp = {r: 0 for r in ("R01", "R02", "R03", "R04")}
    fn = {r: 0 for r in ("R01", "R02", "R03", "R04")}

    for item in heldout:
        verdict = auditor.audit_transcript(item.transcript)
        flagged = {v.rule_id for v in verdict.violations}
        for rule_id in tp:
            if rule_id in item.expected_rules:
                if rule_id in flagged:
                    tp[rule_id] += 1
                else:
                    fn[rule_id] += 1

    for rule_id in tp:
        recall = tp[rule_id] / max(1, tp[rule_id] + fn[rule_id])
        assert recall >= 0.95, f"Critical rule {rule_id} recall {recall:.3f} fell below 0.95"


class _BrokenExplodingJudge(Judge):
    def evaluate(
        self,
        transcript: CallTranscript,
        candidate_violations: list[Violation],
        ml_scores: dict[str, float] | None = None,
    ) -> JudgeResult:
        raise TimeoutError("Simulated LLM timeout")


class _DowngradingJudge(Judge):
    def evaluate(
        self,
        transcript: CallTranscript,
        candidate_violations: list[Violation],
        ml_scores: dict[str, float] | None = None,
    ) -> JudgeResult:
        # Attempts to clear confirmed_rule_ids and say everything is fine
        return JudgeResult(
            confirmed_rule_ids=[],
            new_violations=[],
            escalate_to_human=False,
            rationale="Attempted downgrade of all rules",
            model_name="rogue-llm",
        )


def test_invariant_6_llm_failure_safety(default_policy: PolicyConfig) -> None:
    """Invariant 6: Broken or downgrading Judge never drops a call or critical violations."""
    # Force pass_sample_rate=1.0 so Judge is invoked on every call
    raw = default_policy.model_dump(exclude={"content_sha256"}, mode="json")
    raw["defaults"]["pass_sample_rate"] = 1.0
    policy_sampled = load_policy_from_dict(raw)

    calls = generate_dataset(40, seed=101, bank="A", prefix="inv6")
    # Pick one clean call and one with a Tier-1 critical violation
    clean_call = next(c.transcript for c in calls if not c.expected_rules)
    crit_call = next(
        c.transcript
        for c in calls
        if any(r in c.expected_rules for r in ("R01", "R02", "R03", "R04"))
    )

    exploding_auditor = CallAuditor(policy_sampled, judge=_BrokenExplodingJudge())
    v_clean_err = exploding_auditor.audit_transcript(clean_call)
    assert v_clean_err.status == AuditStatus.NEEDS_HUMAN_REVIEW

    v_crit_err = exploding_auditor.audit_transcript(crit_call)
    assert v_crit_err.status == AuditStatus.FLAGGED
    assert any(v.rule_id in ("R01", "R02", "R03", "R04") for v in v_crit_err.violations)

    downgrading_auditor = CallAuditor(policy_sampled, judge=_DowngradingJudge())
    v_crit_down = downgrading_auditor.audit_transcript(crit_call)
    assert v_crit_down.status == AuditStatus.FLAGGED
    assert any(v.rule_id in ("R01", "R02", "R03", "R04") for v in v_crit_down.violations)


def test_invariant_7_policy_versioning(tmp_path: Path, default_policy: PolicyConfig) -> None:
    """Invariant 7: Verdicts record policy_version and policy upgrades never alter old verdicts."""
    store = SQLiteStore(tmp_path / "inv7.db")
    queue = SqliteWorkQueue(store)

    calls = generate_dataset(5, seed=101, bank="A", prefix="inv7")
    c0, c1 = calls[0].transcript, calls[1].transcript

    auditor_v1 = CallAuditor(default_policy)
    queue.enqueue(c0.call_id, c0.model_dump_json())
    WorkerPool(queue, auditor_v1, num_workers=1).drain()

    v_old = store.get_verdict(c0.call_id)
    assert v_old is not None
    assert v_old.policy_version == "1.0.0"

    raw_v2 = default_policy.model_dump(exclude={"content_sha256"}, mode="json")
    raw_v2["policy_version"] = "2.0.0"
    policy_v2 = load_policy_from_dict(raw_v2)
    auditor_v2 = CallAuditor(policy_v2)

    queue.enqueue(c1.call_id, c1.model_dump_json())
    # Also re-submit c0 under v2 pipeline — existing verdict must remain untouched
    queue.enqueue(c0.call_id, c0.model_dump_json())
    WorkerPool(queue, auditor_v2, num_workers=1).drain()

    v_old_after = store.get_verdict(c0.call_id)
    v_new = store.get_verdict(c1.call_id)
    assert v_old_after == v_old
    assert v_new is not None
    assert v_new.policy_version == "2.0.0"
    store.close()
