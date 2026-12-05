"""Tests for Tier-2 calibrated ML classifier and Tier-3 Stub/Ollama judges."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from voice_audit.datagen.generator import generate_dataset
from voice_audit.domain.models import AuditStatus, PolicyConfig
from voice_audit.judge.ollama import OllamaJudge
from voice_audit.judge.stub import StubJudge
from voice_audit.ml.classifier import SOFT_RULES, Tier2Classifier
from voice_audit.monitoring.stats import compute_calibration_ece
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.policy.loader import load_policy_from_dict


def test_tier2_train_save_load_and_calibration(
    tmp_path: Path, default_policy: PolicyConfig
) -> None:
    dev = generate_dataset(600, seed=101, bank="A", prefix="ml-dev")
    held = generate_dataset(300, seed=202, bank="B", prefix="ml-held")

    clf = Tier2Classifier.train(dev, seed=42)
    assert clf.is_trained
    model_path = tmp_path / "tier2.pkl"
    clf.save(model_path)
    loaded = Tier2Classifier.load(model_path)

    probs_orig = clf.predict_batch([c.transcript for c in held[:20]])
    probs_load = loaded.predict_batch([c.transcript for c in held[:20]])
    assert probs_orig == probs_load

    # Verify reasonable calibration (ECE) on soft rules over held-out Bank B
    all_probs = loaded.predict_batch([c.transcript for c in held])
    for rule_id in SOFT_RULES:
        y_true = [1 if rule_id in c.expected_rules else 0 for c in held]
        y_prob = [s[rule_id] for s in all_probs]
        ece, curve = compute_calibration_ece(y_true, y_prob, n_bins=5)
        assert len(curve) > 0
        assert ece < 0.25, f"ECE too high for {rule_id}: {ece:.3f}"


def test_stub_judge_ambiguity_escalation(default_policy: PolicyConfig) -> None:
    judge = StubJudge(ambiguity_low=0.35, ambiguity_high=0.70)
    calls = generate_dataset(5, seed=101, bank="A", prefix="stub")
    clean = next(c.transcript for c in calls if not c.expected_rules)

    res_ambig = judge.evaluate(clean, [], {"R05": 0.52})
    assert res_ambig.escalate_to_human is True

    res_low = judge.evaluate(clean, [], {"R05": 0.12})
    assert res_low.escalate_to_human is False


def test_ollama_judge_success_and_malformed_fallback(default_policy: PolicyConfig) -> None:
    calls = generate_dataset(5, seed=101, bank="A", prefix="ollama")
    clean = next(c.transcript for c in calls if not c.expected_rules)

    # 1. Valid JSON response
    def ok_handler(request: httpx.Request) -> httpx.Response:
        payload = json.dumps(
            {
                "flagged_rules": ["R06"],
                "escalate_to_human": False,
                "rationale": "Veiled intimidation detected.",
            }
        )
        return httpx.Response(200, json={"response": payload})

    ok_client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    judge_ok = OllamaJudge(default_policy, client=ok_client, max_retries=0)
    res_ok = judge_ok.evaluate(clean, [], {"R06": 0.50})
    assert res_ok.fallback_used is False
    assert [v.rule_id for v in res_ok.new_violations] == ["R06"]

    # 2. Malformed JSON response -> retries -> safe fallback to human review
    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "not-json{{"})

    bad_client = httpx.Client(transport=httpx.MockTransport(bad_handler))
    judge_bad = OllamaJudge(default_policy, client=bad_client, max_retries=1)
    res_bad = judge_bad.evaluate(clean, [], {"R06": 0.50})
    assert res_bad.fallback_used is True
    assert res_bad.escalate_to_human is True

    # Ensure pipeline maps fallback to NEEDS_HUMAN_REVIEW cleanly
    raw = default_policy.model_dump(exclude={"content_sha256"}, mode="json")
    raw["defaults"]["pass_sample_rate"] = 1.0
    sampled_policy = load_policy_from_dict(raw)
    auditor = CallAuditor(sampled_policy, judge=judge_bad)
    verdict = auditor.audit_transcript(clean)
    assert verdict.status == AuditStatus.NEEDS_HUMAN_REVIEW
