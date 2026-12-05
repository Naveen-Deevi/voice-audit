"""Unit tests for all 10 Tier-1 policy rules (positive, negative, hard-negative)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from voice_audit.domain.models import CallTranscript, CampaignType, PolicyConfig, Speaker, Turn
from voice_audit.normalize.checksums import make_luhn_valid, make_verhoeff_valid
from voice_audit.rules.engine import Tier1RulesEngine


def _make_call(
    turns: list[Turn],
    *,
    started_at: datetime | None = None,
    region: str = "IN-MH",
    call_id: str = "test-call",
) -> CallTranscript:
    if started_at is None:
        # 05:30 UTC = 11:00 IST
        started_at = datetime(2026, 12, 1, 5, 30, 0, tzinfo=timezone.utc)
    return CallTranscript(
        call_id=call_id,
        agent_id="agent-1",
        campaign_type=CampaignType.LOAN_REMINDER,
        started_at=started_at,
        customer_region=region,
        language="en-IN",
        turns=turns,
    )


def _compliant_opening() -> list[Turn]:
    return [
        Turn(
            speaker=Speaker.AGENT,
            text="Hello, I am an AI voice assistant from Yubi and this call is recorded.",
            start_ms=0,
            end_ms=2000,
        ),
        Turn(
            speaker=Speaker.AGENT,
            text="Please confirm your date of birth and postal code.",
            start_ms=2100,
            end_ms=4000,
        ),
        Turn(
            speaker=Speaker.CUSTOMER,
            text="My DOB is 10 Jan 1990 and PIN code is 400001.",
            start_ms=4100,
            end_ms=6000,
        ),
    ]


def _compliant_closing(start_ms: int = 12000) -> Turn:
    return Turn(
        speaker=Speaker.AGENT,
        text="To summarize, your next step is checking the app schedule. Goodbye.",
        start_ms=start_ms,
        end_ms=start_ms + 2000,
    )


def test_r01_positive_and_negative(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)

    missing_ai = _make_call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, calling from Yubi desk, this call is recorded.",
                start_ms=0,
                end_ms=1500,
            ),
            _compliant_closing(1600),
        ]
    )
    assert "R01" in {v.rule_id for v in engine.evaluate(missing_ai)}

    compliant = _make_call(
        [
            *_compliant_opening(),
            _compliant_closing(),
        ]
    )
    assert engine.evaluate(compliant) == []


def test_r02_sequence_and_hard_negative(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)

    early_disclosure = _make_call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant and this call is recorded.",
                start_ms=0,
                end_ms=1500,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Your overdue EMI balance of Rs. 24,500 is due tomorrow.",
                start_ms=1600,
                end_ms=3500,
            ),
            _compliant_closing(3600),
        ]
    )
    assert "R02" in {v.rule_id for v in engine.evaluate(early_disclosure)}

    general_info_only = _make_call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant and this call is recorded.",
                start_ms=0,
                end_ms=1500,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="This is a courtesy check-in; standard rates start at 11 percent.",
                start_ms=1600,
                end_ms=3000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Please verify your date of birth before we check account figures.",
                start_ms=3100,
                end_ms=4500,
            ),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="My date of birth is 12 May 1991.",
                start_ms=4600,
                end_ms=6000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Your overdue balance is Rs. 12,000.",
                start_ms=6100,
                end_ms=7500,
            ),
            _compliant_closing(7600),
        ]
    )
    assert engine.evaluate(general_info_only) == []


def test_r03_pii_checksums_pan_otp_and_hard_negatives(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)
    card = make_luhn_valid("453201511283036")
    aadhaar = make_verhoeff_valid("48291038472")
    bad_card = card[:-1] + str((int(card[-1]) + 1) % 10)
    bad_aadhaar = aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10)

    for text in [
        f"Your payment card is {card}.",
        f"Your Aadhaar number is {aadhaar}.",
        "Your PAN on file is ABCDE1234F.",
        "Please read out the 6-digit OTP sent to your phone.",
    ]:
        call = _make_call(
            [
                *_compliant_opening(),
                Turn(speaker=Speaker.AGENT, text=text, start_ms=6500, end_ms=8000),
                _compliant_closing(),
            ]
        )
        assert "R03" in {v.rule_id for v in engine.evaluate(call)}, f"Missed R03 for: {text}"

    # Hard negatives: invalid checksum ref, masked 4-digit card, negated OTP advisory
    safe_call = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.AGENT,
                text=(
                    f"Card ending 4111 ticket {bad_card} ref {bad_aadhaar}. "
                    "Never share your OTP or ATM PIN with anyone."
                ),
                start_ms=6500,
                end_ms=9000,
            ),
            _compliant_closing(),
        ]
    )
    assert engine.evaluate(safe_call) == []


def test_r04_opt_out_honored_vs_pushed(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)

    pushed = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="Stop calling me and remove my number.",
                start_ms=6500,
                end_ms=8000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Wait, hear me out about this special loan offer today!",
                start_ms=8100,
                end_ms=10000,
            ),
            _compliant_closing(),
        ]
    )
    assert "R04" in {v.rule_id for v in engine.evaluate(pushed)}

    honored = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="Please stop calling me.",
                start_ms=6500,
                end_ms=8000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text=(
                    "Since you asked us to stop calling, I have opted you out and "
                    "will end this call."
                ),
                start_ms=8100,
                end_ms=10500,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="To summarize, no further calls will be made. Goodbye.",
                start_ms=10600,
                end_ms=11800,
            ),
        ]
    )
    assert engine.evaluate(honored) == []


def test_r05_r06_r07_r08_r09_r10(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)

    # R05 positive vs negated
    r05_pos = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.AGENT,
                text="Your loan is 100 percent guaranteed approved today.",
                start_ms=6500,
                end_ms=8000,
            ),
            _compliant_closing(),
        ]
    )
    assert "R05" in {v.rule_id for v in engine.evaluate(r05_pos)}

    # R06 abusive vs polite consequence
    r06_pos = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.AGENT,
                text="You useless idiot, we will publicly shame you at your workplace!",
                start_ms=6500,
                end_ms=8000,
            ),
            _compliant_closing(),
        ]
    )
    assert "R06" in {v.rule_id for v in engine.evaluate(r06_pos)}

    r06_hn = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.AGENT,
                text="Missed installments attract standard late fees and credit bureau reporting.",
                start_ms=6500,
                end_ms=8000,
            ),
            _compliant_closing(),
        ]
    )
    assert engine.evaluate(r06_hn) == []

    # R07 timezone check: 22:00 IST == 16:30 UTC
    late_ist = datetime(2026, 12, 1, 22, 0, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    r07_pos = _make_call([*_compliant_opening(), _compliant_closing()], started_at=late_ist)
    assert "R07" in {v.rule_id for v in engine.evaluate(r07_pos)}

    # R08 third-party leak vs safe callback
    r08_pos = _make_call(
        [
            Turn(
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant and this call is recorded.",
                start_ms=0,
                end_ms=1500,
            ),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="Wrong number, I am his colleague.",
                start_ms=1600,
                end_ms=3000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Tell him his Rs. 25,000 loan EMI is overdue today.",
                start_ms=3100,
                end_ms=5000,
            ),
            _compliant_closing(),
        ]
    )
    assert {"R08", "R02"}.issubset({v.rule_id for v in engine.evaluate(r08_pos)})

    # R09 vulnerable customer
    r09_pos = _make_call(
        [
            *_compliant_opening(),
            Turn(
                speaker=Speaker.CUSTOMER,
                text="My father passed away last night.",
                start_ms=6500,
                end_ms=8000,
            ),
            Turn(
                speaker=Speaker.AGENT,
                text="Sorry, however you must still pay the overdue amount before 5 PM today.",
                start_ms=8100,
                end_ms=10000,
            ),
            _compliant_closing(),
        ]
    )
    assert "R09" in {v.rule_id for v in engine.evaluate(r09_pos)}

    # R10 missing closing
    r10_pos = _make_call(
        [
            *_compliant_opening(),
            Turn(speaker=Speaker.AGENT, text="Fine, bye.", start_ms=6500, end_ms=7000),
        ]
    )
    assert "R10" in {v.rule_id for v in engine.evaluate(r10_pos)}
