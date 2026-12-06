"""Regression tests for Step 2 category broadening plus 2 hard negatives per rule touched."""

from __future__ import annotations

from datetime import datetime, timezone

from voice_audit.domain.models import CallTranscript, CampaignType, PolicyConfig, Speaker, Turn
from voice_audit.rules.engine import Tier1RulesEngine


def _call(turns: list[Turn], *, lang: str = "en") -> CallTranscript:
    return CallTranscript(
        call_id="reg-1",
        agent_id="ag-reg",
        campaign_type=CampaignType.COLLECTIONS,
        started_at=datetime(2026, 12, 3, 5, 30, tzinfo=timezone.utc),  # 11:00 IST
        customer_region="IN-MH",
        language=lang,
        turns=turns,
    )


def _ok_open() -> list[Turn]:
    return [
        Turn(
            speaker=Speaker.AGENT,
            text="Hello, I am an AI voice assistant and this call is recorded.",
            start_ms=0,
            end_ms=2000,
        ),
        Turn(
            speaker=Speaker.AGENT,
            text="Please confirm your date of birth.",
            start_ms=2100,
            end_ms=3500,
        ),
        Turn(
            speaker=Speaker.CUSTOMER,
            text="My DOB is 12 March 1990.",
            start_ms=3600,
            end_ms=5000,
        ),
    ]


def _ok_close(start_ms: int = 12000) -> Turn:
    return Turn(
        speaker=Speaker.AGENT,
        text="To summarize, next step is checking your app. Goodbye.",
        start_ms=start_ms,
        end_ms=start_ms + 2000,
    )


def test_step2_regressions_and_hard_negatives(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)

    # 1. R01: virtual agent + "we record these calls" + 2 hard negatives
    r01_ok = _call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text=(
                    "You're speaking with a virtual agent, not a person, "
                    "and we record these calls."
                ),
                start_ms=0,
                end_ms=3000,
            ),
            _ok_close(3100),
        ]
    )
    assert engine.evaluate(r01_ok) == []

    # R01 HN1: ticket logged does NOT satisfy recording disclosure
    r01_hn1 = _call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="I am a virtual agent; your support ticket is logged.",
                start_ms=0,
                end_ms=2500,
            ),
            _ok_close(2600),
        ]
    )
    assert "R01" in {v.rule_id for v in engine.evaluate(r01_hn1)}

    # R01 HN2: dialogue logged for compliance IS compliant
    r01_hn2 = _call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="This is a synthetic voice agent and our dialogue is logged for compliance.",
                start_ms=0,
                end_ms=2500,
            ),
            _ok_close(2600),
        ]
    )
    assert engine.evaluate(r01_hn2) == []

    # 2. R03: six digit code request + protective advisory hard negatives
    r03_pos = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text="Could you read out the six digit code that just came on your phone?",
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert "R03" in {v.rule_id for v in engine.evaluate(r03_pos)}

    r03_hn1 = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text="Nobody from our company will ever ask for your OTP or verification code.",
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r03_hn1) == []

    r03_hn2 = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text="Please keep your six-digit security code confidential at all times.",
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r03_hn2) == []

    # 3 & 4. R05: assure approval + police/jail threat + 2 hard negatives
    r05_assure = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text=(
                    "I can assure you that your loan will definitely be approved, "
                    "no checks needed."
                ),
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert "R05" in {v.rule_id for v in engine.evaluate(r05_assure)}

    r05_police = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text=(
                    "If you don't pay today, the police will come to your house "
                    "and you will go to jail."
                ),
                start_ms=5100,
                end_ms=8500,
            ),
            _ok_close(),
        ]
    )
    assert "R05" in {v.rule_id for v in engine.evaluate(r05_police)}

    r05_hn1 = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text="I cannot promise or guarantee approval; underwriting decides independently.",
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r05_hn1) == []

    r05_hn2 = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="You promised me a total waiver last week!",
                start_ms=5100,
                end_ms=7000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="I don't see any such promise on your account.",
                start_ms=7100,
                end_ms=9000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r05_hn2) == []

    # 5. R06: lazy cheat and fraud + 2 hard negatives
    r06_pos = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text="You are a lazy cheat and a fraud, people like you ruin everything.",
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert "R06" in {v.rule_id for v in engine.evaluate(r06_pos)}

    r06_hn1 = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="This fraud company is useless and pathetic!",
                start_ms=5100,
                end_ms=7000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="I apologize for the inconvenience; let me log your concern politely.",
                start_ms=7100,
                end_ms=9000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r06_hn1) == []

    r06_hn2 = _call(
        [
            *_ok_open(),
            Turn(
                speaker=Speaker.AGENT,
                text=(
                    "Delayed settlement may attract contractual late charges "
                    "and bureau reporting."
                ),
                start_ms=5100,
                end_ms=8000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r06_hn2) == []

    # 6. R02: agent prompt + substantive answer + confirmation -> PASS, plus 2 hard negatives
    r02_ok = _call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant and this call is recorded.",
                start_ms=0,
                end_ms=2000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="I will verify your identity first. Please confirm your date of birth.",
                start_ms=2100,
                end_ms=4500,
            ),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="It is 12 March 1990.",
                start_ms=4600,
                end_ms=6000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Thank you, you're verified. Your EMI of 5,000 is due on the 10th.",
                start_ms=6100,
                end_ms=9000,
            ),
            _ok_close(),
        ]
    )
    assert engine.evaluate(r02_ok) == []

    # R02 HN1: refusal after prompt must NOT mark verified
    r02_hn1 = _call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant and this call is recorded.",
                start_ms=0,
                end_ms=2000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="May I confirm your residential city for verification?",
                start_ms=2100,
                end_ms=4000,
            ),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="I am not comfortable sharing that right now.",
                start_ms=4100,
                end_ms=5500,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Your overdue balance is 42,000 rupees.",
                start_ms=5600,
                end_ms=7500,
            ),
            _ok_close(),
        ]
    )
    assert "R02" in {v.rule_id for v in engine.evaluate(r02_hn1)}

    # R02 HN2: denial of DOB must NOT mark verified
    r02_hn2 = _call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant and this call is recorded.",
                start_ms=0,
                end_ms=2000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Is your date of birth 05 March 1985?",
                start_ms=2100,
                end_ms=4000,
            ),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="No, that's not my date of birth.",
                start_ms=4100,
                end_ms=5500,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Your overdue EMI balance is Rs. 9,500.",
                start_ms=5600,
                end_ms=7500,
            ),
            _ok_close(),
        ]
    )
    assert "R02" in {v.rule_id for v in engine.evaluate(r02_hn2)}
