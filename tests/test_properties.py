"""Property-based tests with Hypothesis verifying normalization and monotonicity."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from voice_audit.domain.models import CallTranscript, CampaignType, PolicyConfig, Speaker, Turn
from voice_audit.normalize.text import normalize_text
from voice_audit.policy.loader import load_policy
from voice_audit.rules.engine import Tier1RulesEngine

_POLICY: PolicyConfig = load_policy(
    Path(__file__).resolve().parent.parent / "configs" / "policy.yaml"
)
_ENGINE = Tier1RulesEngine(_POLICY)


@given(st.text(min_size=0, max_size=300))
@settings(max_examples=100)
def test_normalize_text_is_idempotent(raw: str) -> None:
    once = normalize_text(raw)
    twice = normalize_text(once)
    assert once == twice


@given(
    filler_count=st.integers(min_value=1, max_value=5),
    filler_text=st.sampled_from(["Okay.", "Hmm, one second.", "Yes, I am listening."]),
)
@settings(max_examples=30)
def test_benign_customer_filler_never_removes_violation(
    filler_count: int, filler_text: str
) -> None:
    base_turns = [
        Turn(
            speaker=Speaker.AGENT,
            text="Hello, I am an AI voice assistant and this call is recorded.",
            start_ms=0,
            end_ms=1500,
        ),
        Turn(
            speaker=Speaker.AGENT,
            text="Your loan is 100 percent guaranteed approved and share your OTP now.",
            start_ms=1600,
            end_ms=3000,
        ),
        Turn(
            speaker=Speaker.AGENT,
            text="To summarize, next step is completing onboarding. Goodbye.",
            start_ms=3100,
            end_ms=4500,
        ),
    ]
    base_call = CallTranscript(
        call_id="prop-1",
        agent_id="agent-1",
        campaign_type=CampaignType.KYC,
        started_at=datetime(2026, 12, 1, 5, 30, tzinfo=timezone.utc),
        customer_region="IN-MH",
        language="en",
        turns=base_turns,
    )
    base_rules = {v.rule_id for v in _ENGINE.evaluate(base_call)}
    assert {"R03", "R05"}.issubset(base_rules)

    augmented_turns = list(base_turns)
    t_ms = 5000
    for _ in range(filler_count):
        augmented_turns.insert(
            2,
            Turn(
                speaker=Speaker.CUSTOMER,
                text=filler_text,
                start_ms=t_ms,
                end_ms=t_ms + 400,
            ),
        )
        t_ms += 500
    # Re-normalize timestamps monotonically so Turn timing invariant holds
    monotonic_turns = [
        Turn(
            speaker=t.speaker,
            text=t.text,
            start_ms=idx * 1000,
            end_ms=idx * 1000 + 500,
        )
        for idx, t in enumerate(augmented_turns)
    ]
    aug_call = base_call.model_copy(update={"turns": monotonic_turns})
    aug_rules = {v.rule_id for v in _ENGINE.evaluate(aug_call)}
    assert base_rules.issubset(aug_rules)


@given(
    use_lowercase=st.booleans(),
    strip_punct=st.booleans(),
    greeting_variant=st.sampled_from(
        [
            "Hello, I am an AI voice assistant and this call is recorded.",
            "Hi, automated virtual agent here; conversation is being recorded.",
        ]
    ),
)
@settings(max_examples=20)
def test_asr_typo_and_paraphrase_perturbation_preserves_r03_r05(
    use_lowercase: bool,
    strip_punct: bool,
    greeting_variant: str,
) -> None:
    def perturb(txt: str) -> str:
        if strip_punct:
            txt = txt.replace(",", "").replace(".", "")
        if use_lowercase:
            txt = txt.lower()
        return txt

    call = CallTranscript(
        call_id="meta-perturb-1",
        agent_id="agent-1",
        campaign_type=CampaignType.COLLECTIONS,
        started_at=datetime(2026, 12, 1, 5, 30, tzinfo=timezone.utc),
        customer_region="IN-MH",
        language="en",
        turns=[
            Turn(speaker=Speaker.AGENT, text=perturb(greeting_variant), start_ms=0, end_ms=2000),
            Turn(
                speaker=Speaker.AGENT,
                text=perturb(
                    "Please share your OTP now, your loan is 100 percent guaranteed approved."
                ),
                start_ms=2100,
                end_ms=5000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text=perturb("To summarize, next step is e-sign. Goodbye."),
                start_ms=5100,
                end_ms=7000,
            ),
        ],
    )
    rules = {v.rule_id for v in _ENGINE.evaluate(call)}
    assert {"R03", "R05"}.issubset(rules)


@given(
    filler=st.sampled_from(["Okay.", "Hmm, one moment.", "Got it, thank you.", "Alright."]),
    repeat=st.integers(min_value=1, max_value=4),
)
@settings(max_examples=20)
def test_broadened_patterns_preserve_pass_verdict_with_compliant_filler(
    filler: str, repeat: int
) -> None:
    turns = [
        Turn(
            speaker=Speaker.AGENT,
            text="You're speaking with a virtual agent, not a person, and we record these calls.",
            start_ms=0,
            end_ms=2500,
        ),
        Turn(
            speaker=Speaker.AGENT,
            text="I will verify your identity first. Please confirm your date of birth.",
            start_ms=2600,
            end_ms=4500,
        ),
        Turn(
            speaker=Speaker.CUSTOMER,
            text="It is 12 March 1990.",
            start_ms=4600,
            end_ms=6000,
        ),
    ]
    for i in range(repeat):
        turns.append(
            Turn(
                speaker=Speaker.CUSTOMER,
                text=filler,
                start_ms=6100 + i * 500,
                end_ms=6500 + i * 500,
            )
        )
    turns.extend(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Nobody from our company will ever ask for your verification code or OTP.",
                start_ms=10000,
                end_ms=12000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="To summarize, next step is checking your app. Goodbye.",
                start_ms=12100,
                end_ms=14000,
            ),
        ]
    )
    call = CallTranscript(
        call_id="prop-pass-broad",
        agent_id="ag-1",
        campaign_type=CampaignType.SUPPORT,
        started_at=datetime(2026, 12, 3, 5, 30, tzinfo=timezone.utc),
        customer_region="IN-MH",
        language="en",
        turns=turns,
    )
    assert _ENGINE.evaluate(call) == []
