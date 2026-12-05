"""Tier-3 Judge interface and response schema."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from voice_audit.domain.models import CallTranscript, Violation


class JudgeResult(BaseModel):
    """Structured outcome returned by any Tier-3 Judge implementation."""

    model_config = ConfigDict(extra="forbid")

    confirmed_rule_ids: list[str] = Field(default_factory=list)
    new_violations: list[Violation] = Field(default_factory=list)
    escalate_to_human: bool = False
    rationale: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    fallback_used: bool = False


class Judge(ABC):
    """Abstract Tier-3 Judge interface."""

    @abstractmethod
    def evaluate(
        self,
        transcript: CallTranscript,
        candidate_violations: list[Violation],
        ml_scores: dict[str, float] | None = None,
    ) -> JudgeResult:
        """Evaluate ambiguous or sampled calls and return a validated JudgeResult."""
