"""Deterministic offline StubJudge (default for offline evaluation and tests)."""

from __future__ import annotations

from voice_audit.domain.models import CallTranscript, Violation
from voice_audit.judge.base import Judge, JudgeResult


class StubJudge(Judge):
    """Deterministic offline judge that preserves Tier-1 findings and escalates ambiguity."""

    def __init__(
        self,
        *,
        ambiguity_low: float = 0.35,
        ambiguity_high: float = 0.70,
    ) -> None:
        self.ambiguity_low = ambiguity_low
        self.ambiguity_high = ambiguity_high

    def evaluate(
        self,
        transcript: CallTranscript,
        candidate_violations: list[Violation],
        ml_scores: dict[str, float] | None = None,
    ) -> JudgeResult:
        del transcript
        scores = ml_scores or {}
        max_score = max(scores.values(), default=0.0)
        confirmed = [v.rule_id for v in candidate_violations]

        in_ambiguity = (
            not candidate_violations and self.ambiguity_low <= max_score < self.ambiguity_high
        )
        if in_ambiguity:
            return JudgeResult(
                confirmed_rule_ids=confirmed,
                new_violations=[],
                escalate_to_human=True,
                rationale=(
                    f"StubJudge escalated call with ambiguous ML risk score "
                    f"({max_score:.3f} in [{self.ambiguity_low:.2f}, {self.ambiguity_high:.2f}))."
                ),
                model_name="stub-offline-v1",
                fallback_used=False,
            )

        return JudgeResult(
            confirmed_rule_ids=confirmed,
            new_violations=[],
            escalate_to_human=False,
            rationale="StubJudge verified candidate findings offline.",
            model_name="stub-offline-v1",
            fallback_used=False,
        )
