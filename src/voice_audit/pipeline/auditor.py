"""Tiered auditing orchestrator (Tier-1 rules -> Tier-2 ML -> Tier-3 Judge -> Verdict)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

from pydantic import ValidationError

from voice_audit import AUDITOR_VERSION
from voice_audit.domain.models import (
    AuditStatus,
    AuditVerdict,
    CallTranscript,
    PolicyConfig,
    Violation,
)
from voice_audit.judge.base import Judge
from voice_audit.judge.stub import StubJudge
from voice_audit.ml.classifier import Tier2Classifier
from voice_audit.rules.engine import Tier1RulesEngine

MAX_PAYLOAD_BYTES = 512 * 1024


def deterministic_sample(call_id: str, sample_rate: float) -> bool:
    """Deterministically sample a call_id at sample_rate without RNG state."""
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    digest = hashlib.sha256(call_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / 2**32
    return bucket < sample_rate


class CallAuditor:
    """Coordinates Tier-1, Tier-2, and Tier-3 evaluation with quarantine safety."""

    def __init__(
        self,
        policy: PolicyConfig,
        *,
        rules_engine: Tier1RulesEngine | None = None,
        classifier: Tier2Classifier | None = None,
        judge: Judge | None = None,
        auditor_version: str = AUDITOR_VERSION,
        max_payload_bytes: int = MAX_PAYLOAD_BYTES,
    ) -> None:
        self.policy = policy
        self.rules_engine = rules_engine or Tier1RulesEngine(policy)
        self.classifier = classifier
        self.judge: Judge = judge or StubJudge(
            ambiguity_low=policy.defaults.ambiguity_low,
            ambiguity_high=policy.defaults.ambiguity_high,
        )
        self.auditor_version = auditor_version
        self.max_payload_bytes = max_payload_bytes

    def _quarantine_verdict(
        self,
        call_id: str,
        reason: str,
        started_ns: int,
    ) -> AuditVerdict:
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        return AuditVerdict(
            call_id=call_id,
            status=AuditStatus.ERROR_QUARANTINED,
            violations=[],
            policy_version=self.policy.policy_version,
            auditor_version=self.auditor_version,
            processed_at=datetime.now(timezone.utc),
            latency_ms=round(elapsed_ms, 4),
            quarantine_reason=reason[:500],
        )

    def _parse_raw(self, call_id_hint: str, payload_json: str) -> CallTranscript | AuditVerdict:
        started_ns = time.perf_counter_ns()
        encoded_len = len(payload_json.encode("utf-8", errors="replace"))
        if encoded_len > self.max_payload_bytes:
            return self._quarantine_verdict(
                call_id_hint,
                f"Payload exceeded max size ({encoded_len} > {self.max_payload_bytes} bytes)",
                started_ns,
            )
        try:
            raw_obj = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            return self._quarantine_verdict(
                call_id_hint, f"Malformed JSON payload: {exc}", started_ns
            )
        if not isinstance(raw_obj, dict):
            return self._quarantine_verdict(
                call_id_hint, "Transcript JSON root must be an object", started_ns
            )
        try:
            return CallTranscript.model_validate(raw_obj)
        except (ValidationError, ValueError) as exc:
            return self._quarantine_verdict(
                call_id_hint, f"Schema validation failed: {exc}", started_ns
            )

    def audit_raw(self, call_id_hint: str, payload_json: str) -> AuditVerdict:
        """Parse and audit a raw JSON payload, quarantining malformed inputs safely."""
        parsed = self._parse_raw(call_id_hint, payload_json)
        if isinstance(parsed, AuditVerdict):
            return parsed
        return self.audit_transcript(parsed)

    def audit_batch_raw(self, items: list[tuple[str, str]]) -> list[AuditVerdict]:
        """Audit a batch of raw payloads, vectorizing Tier-2 ML across valid transcripts."""
        parsed_items: list[tuple[int, CallTranscript]] = []
        verdicts: list[AuditVerdict | None] = [None] * len(items)

        for idx, (call_id_hint, payload_json) in enumerate(items):
            parsed = self._parse_raw(call_id_hint, payload_json)
            if isinstance(parsed, AuditVerdict):
                verdicts[idx] = parsed
            else:
                parsed_items.append((idx, parsed))

        batch_ml_scores: list[dict[str, float]] = []
        t2_per_call_ms = 0.0
        if parsed_items and self.classifier is not None and self.classifier.is_trained:
            t2_start = time.perf_counter_ns()
            batch_ml_scores = self.classifier.predict_batch([c for _, c in parsed_items])
            t2_total_ms = (time.perf_counter_ns() - t2_start) / 1_000_000.0
            t2_per_call_ms = t2_total_ms / len(parsed_items)
        else:
            batch_ml_scores = [{} for _ in parsed_items]

        for (orig_idx, call), scores in zip(parsed_items, batch_ml_scores, strict=True):
            verdicts[orig_idx] = self.audit_transcript(
                call,
                precomputed_ml_scores=scores,
                precomputed_t2_ms=t2_per_call_ms,
            )

        return [v for v in verdicts if v is not None]

    def audit_transcript(
        self,
        call: CallTranscript,
        *,
        precomputed_ml_scores: dict[str, float] | None = None,
        precomputed_t2_ms: float | None = None,
    ) -> AuditVerdict:
        """Audit a validated CallTranscript across Tier 1, Tier 2, and Tier 3."""
        total_start_ns = time.perf_counter_ns()

        # Tier 1: deterministic rules
        t1_start = time.perf_counter_ns()
        tier1_violations = self.rules_engine.evaluate(call)
        tier1_ms = (time.perf_counter_ns() - t1_start) / 1_000_000.0

        # Tier 2: calibrated ML classifier
        if precomputed_ml_scores is not None:
            ml_scores = precomputed_ml_scores
            tier2_ms = precomputed_t2_ms if precomputed_t2_ms is not None else 0.0
        elif self.classifier is not None and self.classifier.is_trained:
            t2_start = time.perf_counter_ns()
            ml_scores = self.classifier.predict_one(call)
            tier2_ms = (time.perf_counter_ns() - t2_start) / 1_000_000.0
        else:
            ml_scores = {}
            tier2_ms = 0.0

        tier1_rule_ids = {v.rule_id for v in tier1_violations}
        tier2_violations: list[Violation] = []
        if self.classifier is not None and self.classifier.is_trained and ml_scores:
            tier2_violations = self.classifier.score_to_violations(
                call,
                ml_scores,
                self.policy,
                existing_rule_ids=tier1_rule_ids,
            )

        candidate_violations = [*tier1_violations, *tier2_violations]
        max_ml_score = max(ml_scores.values(), default=0.0)
        in_ambiguity = (
            not candidate_violations
            and self.policy.defaults.ambiguity_low
            <= max_ml_score
            < self.policy.defaults.ambiguity_high
        )
        sampled_for_review = (
            not candidate_violations
            and deterministic_sample(call.call_id, self.policy.defaults.pass_sample_rate)
        )

        # Tier 3: invoke Judge only on ambiguous calls or sampled PASS calls
        judge_invoked = False
        escalate_to_human = False
        judge_new_violations: list[Violation] = []
        tier3_ms = 0.0

        if in_ambiguity or sampled_for_review:
            judge_invoked = True
            t3_start = time.perf_counter_ns()
            try:
                judge_result = self.judge.evaluate(call, candidate_violations, ml_scores)
                escalate_to_human = judge_result.escalate_to_human
                existing_ids = {v.rule_id for v in candidate_violations}
                valid_rule_ids = {r.id for r in self.policy.rules}
                for jv in judge_result.new_violations:
                    if jv.rule_id in valid_rule_ids and jv.rule_id not in existing_ids:
                        judge_new_violations.append(jv)
            except Exception:
                # Judge failures must never drop a call or downgrade Tier-1 violations
                escalate_to_human = True
            tier3_ms = (time.perf_counter_ns() - t3_start) / 1_000_000.0

        # Tier-1 violations are immutable and never downgraded or removed by Tier-3
        final_violations = [*tier1_violations, *tier2_violations, *judge_new_violations]
        final_violations.sort(
            key=lambda v: (v.rule_id, -1 if v.turn_index is None else v.turn_index)
        )

        if final_violations:
            status = AuditStatus.FLAGGED
        elif escalate_to_human:
            status = AuditStatus.NEEDS_HUMAN_REVIEW
        else:
            status = AuditStatus.PASS

        total_ms = (time.perf_counter_ns() - total_start_ns) / 1_000_000.0
        return AuditVerdict(
            call_id=call.call_id,
            status=status,
            violations=final_violations,
            policy_version=self.policy.policy_version,
            auditor_version=self.auditor_version,
            processed_at=datetime.now(timezone.utc),
            latency_ms=round(total_ms, 4),
            tier_latencies_ms={
                "tier1": round(tier1_ms, 4),
                "tier2": round(tier2_ms, 4),
                "tier3": round(tier3_ms, 4),
            },
            ml_scores={k: round(v, 4) for k, v in ml_scores.items()},
            judge_invoked=judge_invoked,
            sampled_for_review=sampled_for_review,
        )
