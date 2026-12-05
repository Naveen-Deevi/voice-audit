"""Tests for domain schemas and versioned policy loader."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from voice_audit.domain.models import (
    CallTranscript,
    CampaignType,
    PolicyConfig,
    PolicyValidationError,
    Speaker,
    Turn,
)
from voice_audit.policy.loader import load_policy, load_policy_from_dict


def test_default_policy_loads_all_ten_rules(default_policy: PolicyConfig) -> None:
    assert default_policy.policy_version == "1.0.0"
    assert len(default_policy.content_sha256) == 64
    rule_ids = [r.id for r in default_policy.rules]
    assert rule_ids == [f"R{i:02d}" for i in range(1, 11)]


def test_call_transcript_requires_tz_aware_started_at() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        CallTranscript(
            call_id="c-1",
            agent_id="a-1",
            campaign_type=CampaignType.LOAN_REMINDER,
            started_at=datetime(2026, 12, 1, 10, 0, 0),
            customer_region="IN-MH",
            language="en",
            turns=[Turn(speaker=Speaker.AGENT, text="Hello", start_ms=0, end_ms=100)],
        )


def test_turn_rejects_inverted_timestamps() -> None:
    with pytest.raises(ValueError, match="end_ms"):
        Turn(speaker=Speaker.AGENT, text="Hello", start_ms=500, end_ms=100)


def test_policy_rejects_duplicate_rule_ids(tmp_path: Path, default_policy: PolicyConfig) -> None:
    raw = default_policy.model_dump(exclude={"content_sha256"}, mode="json")
    raw["rules"].append(raw["rules"][0])
    with pytest.raises(PolicyValidationError, match="Duplicate rule_id"):
        load_policy_from_dict(raw)


def test_policy_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(PolicyValidationError, match="not found"):
        load_policy(tmp_path / "does_not_exist.yaml")


def test_valid_transcript_roundtrip() -> None:
    call = CallTranscript(
        call_id="call-ok",
        agent_id="agent-7",
        campaign_type=CampaignType.KYC,
        started_at=datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc),
        customer_region="IN-KA",
        language="en-IN",
        turns=[
            Turn(speaker=Speaker.AGENT, text="Hi, I am an AI assistant.", start_ms=0, end_ms=1200)
        ],
    )
    assert call.call_id == "call-ok"
