"""Core Pydantic v2 domain schemas for transcripts, policy, violations, and verdicts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class VoiceAuditError(Exception):
    """Base domain error for voice_audit."""


class QueueFullError(VoiceAuditError):
    """Raised when bounded intake queue reaches capacity (triggers 429 backpressure)."""


class PolicyValidationError(VoiceAuditError):
    """Raised when policy YAML fails schema or invariant validation."""


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"


class CampaignType(str, Enum):
    COLLECTIONS = "collections"
    KYC = "kyc"
    LOAN_REMINDER = "loan_reminder"
    SUPPORT = "support"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Tier(str, Enum):
    RULES = "rules"
    CLASSIFIER = "classifier"
    LLM = "llm"


class AuditStatus(str, Enum):
    PASS = "PASS"
    FLAGGED = "FLAGGED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    ERROR_QUARANTINED = "ERROR_QUARANTINED"


class RuleType(str, Enum):
    SEQUENCE = "sequence"
    PRESENCE = "presence"
    ABSENCE = "absence"
    PATTERN = "pattern"
    THRESHOLD = "threshold"


class Turn(BaseModel):
    """Single utterance turn within a call transcript."""

    model_config = ConfigDict(extra="forbid")

    speaker: Speaker
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_timing(self) -> Turn:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"Turn end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms})"
            )
        return self


class CallTranscript(BaseModel):
    """Normalized representation of an autonomous voice agent call transcript."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1, max_length=256)
    agent_id: str = Field(min_length=1, max_length=128)
    campaign_type: CampaignType
    started_at: datetime
    customer_region: str = Field(min_length=1, max_length=64)
    language: str = Field(min_length=1, max_length=32)
    turns: list[Turn] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("call_id", "agent_id", "customer_region", "language")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank")
        return stripped

    @field_validator("started_at")
    @classmethod
    def validate_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("started_at must be timezone-aware")
        return value


class Violation(BaseModel):
    """Evidence-backed policy breach detected on a transcript."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    severity: Severity
    turn_index: int | None = Field(default=None, ge=0)
    evidence_span: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    tier: Tier
    explanation: str = Field(min_length=1)


class AuditVerdict(BaseModel):
    """Terminal audit verdict emitted for every ingested call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    status: AuditStatus
    violations: list[Violation] = Field(default_factory=list)
    policy_version: str = Field(min_length=1)
    auditor_version: str = Field(min_length=1)
    processed_at: datetime
    latency_ms: float = Field(ge=0.0)
    quarantine_reason: str | None = None
    tier_latencies_ms: dict[str, float] = Field(default_factory=dict)
    ml_scores: dict[str, float] = Field(default_factory=dict)
    judge_invoked: bool = False
    sampled_for_review: bool = False

    @field_validator("processed_at")
    @classmethod
    def validate_processed_at_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("processed_at must be timezone-aware")
        return value


class PolicyDefaults(BaseModel):
    """Default routing and monitoring thresholds from policy config."""

    model_config = ConfigDict(extra="forbid")

    ambiguity_low: float = Field(default=0.35, ge=0.0, le=1.0)
    ambiguity_high: float = Field(default=0.70, ge=0.0, le=1.0)
    pass_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    ml_flag_threshold: float = Field(default=0.65, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_band(self) -> PolicyDefaults:
        if self.ambiguity_low >= self.ambiguity_high:
            raise ValueError("ambiguity_low must be strictly less than ambiguity_high")
        return self


class PolicyRule(BaseModel):
    """Single policy rule definition loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    severity: Severity
    rule_type: RuleType
    enabled: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)
    regulatory_rationale: str = Field(min_length=1)


class PolicyConfig(BaseModel):
    """Complete versioned policy specification."""

    model_config = ConfigDict(extra="forbid")

    policy_version: str = Field(min_length=1)
    effective_date: str = Field(min_length=1)
    regulatory_note: str = Field(min_length=1)
    defaults: PolicyDefaults = Field(default_factory=PolicyDefaults)
    region_timezones: dict[str, str] = Field(default_factory=dict)
    rules: list[PolicyRule] = Field(min_length=1)
    content_sha256: str = ""

    def get_rule(self, rule_id: str) -> PolicyRule | None:
        """Return rule matching rule_id or None."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None
