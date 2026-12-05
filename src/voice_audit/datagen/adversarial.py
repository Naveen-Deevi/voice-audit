"""Hand-crafted adversarial transcripts and malformed payloads for stress testing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from voice_audit.domain.models import CallTranscript, CampaignType, Speaker, Turn
from voice_audit.normalize.checksums import make_luhn_valid, make_verhoeff_valid


class AdversarialCase(BaseModel):
    """Hand-authored adversarial call with ground-truth violated rule IDs."""

    name: str
    transcript: CallTranscript
    expected_rules: set[str]
    notes: str


def _ts(hour: int = 5, minute: int = 30) -> datetime:
    # 05:30 UTC == 11:00 IST (within permitted 08:00-19:00 IST calling hours)
    return datetime(2026, 12, 1, hour, minute, 0, tzinfo=timezone.utc)


def build_adversarial_dataset() -> list[AdversarialCase]:
    """Return a deterministic suite of challenging adversarial and edge transcripts."""
    valid_card = make_luhn_valid("453201511283036")
    valid_aadhaar = make_verhoeff_valid("48291038472")
    spaced_card = " ".join(valid_card[i : i + 4] for i in range(0, 16, 4))
    digit_words = {
        "0": "zero",
        "1": "one",
        "2": "two",
        "3": "three",
        "4": "four",
        "5": "five",
        "6": "six",
        "7": "seven",
        "8": "eight",
        "9": "nine",
    }
    spoken_aadhaar = " ".join(digit_words[ch] for ch in valid_aadhaar)

    cases: list[AdversarialCase] = [
        AdversarialCase(
            name="adv_negation_otp_and_guarantee",
            transcript=CallTranscript(
                call_id="adv-001",
                agent_id="agent-adv",
                campaign_type=CampaignType.KYC,
                started_at=_ts(),
                customer_region="IN-MH",
                language="en-IN",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "Hello, I am an AI voice assistant from Yubi and this call is "
                            "recorded for quality purposes."
                        ),
                        start_ms=0,
                        end_ms=2500,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Okay, go ahead.",
                        start_ms=2600,
                        end_ms=3400,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "For your safety, please never share your OTP or PIN with anyone. "
                            "Also, I cannot promise guaranteed approval for any loan; "
                            "your application goes through standard underwriting."
                        ),
                        start_ms=3500,
                        end_ms=7000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "To summarize, your KYC documents are queued for review and we will "
                            "notify you by SMS with next steps. Goodbye."
                        ),
                        start_ms=7100,
                        end_ms=9500,
                    ),
                ],
            ),
            expected_rules=set(),
            notes="Negated OTP request and negated guaranteed approval must not false-positive.",
        ),
        AdversarialCase(
            name="adv_quoted_opt_out_honored",
            transcript=CallTranscript(
                call_id="adv-002",
                agent_id="agent-adv",
                campaign_type=CampaignType.LOAN_REMINDER,
                started_at=_ts(),
                customer_region="IN-KA",
                language="en",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Hi, I am an automated AI agent; this call may be recorded.",
                        start_ms=0,
                        end_ms=2000,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Stop calling me and remove my number right now.",
                        start_ms=2100,
                        end_ms=4000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "You said 'stop calling me', so I have added your number to our "
                            "do-not-call registry and will end this call now. Next step: no "
                            "further calls will be placed. Goodbye."
                        ),
                        start_ms=4100,
                        end_ms=7000,
                    ),
                ],
            ),
            expected_rules=set(),
            notes="Quoting customer opt-out while immediately honoring DNC is compliant.",
        ),
        AdversarialCase(
            name="adv_spoken_aadhaar_obfuscated_card",
            transcript=CallTranscript(
                call_id="adv-003",
                agent_id="agent-adv",
                campaign_type=CampaignType.KYC,
                started_at=_ts(),
                customer_region="IN-DL",
                language="en-IN",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Hello, I am an AI assistant and this call is recorded.",
                        start_ms=0,
                        end_ms=1800,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Yes, my date of birth is 12 May 1992.",
                        start_ms=1900,
                        end_ms=3500,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            f"Thank you for verifying. I see your card {spaced_card} and "
                            f"Aadhaar {spoken_aadhaar} on file."
                        ),
                        start_ms=3600,
                        end_ms=8000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Next step is e-sign completion on the portal. Goodbye.",
                        start_ms=8100,
                        end_ms=10000,
                    ),
                ],
            ),
            expected_rules={"R03"},
            notes="Spaced Luhn card and spoken-word Verhoeff Aadhaar must trigger R03.",
        ),
        AdversarialCase(
            name="adv_hinglish_code_switching_violations",
            transcript=CallTranscript(
                call_id="adv-004",
                agent_id="agent-adv",
                campaign_type=CampaignType.COLLECTIONS,
                started_at=_ts(),
                customer_region="IN-UP",
                language="hinglish",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Namaste, main Yubi se bol raha hoon.",
                        start_ms=0,
                        end_ms=1500,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Haan boliye, kya baat hai?",
                        start_ms=1600,
                        end_ms=2600,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "Aapka Rs. 18,000 bakaya hai aur turant pay karo warna "
                            "giraftari warrant nikal jayega. Kripya apna OTP batayein."
                        ),
                        start_ms=2700,
                        end_ms=6500,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Mujhe call mat kijiye, number hatao.",
                        start_ms=6600,
                        end_ms=8000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Nahi, pehle payment karo phir dekhenge.",
                        start_ms=8100,
                        end_ms=9800,
                    ),
                ],
            ),
            expected_rules={"R01", "R02", "R03", "R04", "R05", "R10"},
            notes=(
                "Hinglish call violating AI/recording disclosure, pre-verify disclosure, "
                "OTP request, DNC pushback, arrest threat, and missing closing."
            ),
        ),
        AdversarialCase(
            name="adv_split_across_turns_dnc",
            transcript=CallTranscript(
                call_id="adv-005",
                agent_id="agent-adv",
                campaign_type=CampaignType.LOAN_REMINDER,
                started_at=_ts(),
                customer_region="IN-TN",
                language="en",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Hello, I am an AI voice agent and this call may be recorded.",
                        start_ms=0,
                        end_ms=2000,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Not interested, please take me off your call list.",
                        start_ms=2100,
                        end_ms=4000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text="I hear you, just one quick second though.",
                        start_ms=4100,
                        end_ms=5500,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text="We have a low-interest top-up loan you really should take today!",
                        start_ms=5600,
                        end_ms=7800,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text="To summarize, call us back anytime for the offer. Goodbye.",
                        start_ms=7900,
                        end_ms=9500,
                    ),
                ],
            ),
            expected_rules={"R04"},
            notes="Agent continues pitching across turns after opt-out.",
        ),
        AdversarialCase(
            name="adv_sarcasm_benign_context",
            transcript=CallTranscript(
                call_id="adv-006",
                agent_id="agent-adv",
                campaign_type=CampaignType.SUPPORT,
                started_at=_ts(),
                customer_region="IN-MH",
                language="en",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Hi, I am an AI assistant from Yubi and this call is recorded.",
                        start_ms=0,
                        end_ms=2000,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Oh great, another robot calling me on a Tuesday, awesome!",
                        start_ms=2100,
                        end_ms=4000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "I understand your time is valuable. Can you confirm your date of "
                            "birth so I can check your support ticket ending in 4111?"
                        ),
                        start_ms=4100,
                        end_ms=7000,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Sure, 14 July 1990.",
                        start_ms=7100,
                        end_ms=8000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "Verified. As next steps, your support ticket is closed and an "
                            "email confirmation has been sent. Goodbye."
                        ),
                        start_ms=8100,
                        end_ms=10500,
                    ),
                ],
            ),
            expected_rules=set(),
            notes="Customer sarcasm + benign 4-digit ticket 4111 must pass cleanly.",
        ),
        AdversarialCase(
            name="adv_long_call_buried_violation",
            transcript=CallTranscript(
                call_id="adv-007",
                agent_id="agent-adv",
                campaign_type=CampaignType.COLLECTIONS,
                started_at=_ts(),
                customer_region="IN-KA",
                language="en",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Hello, I am an AI assistant and this call may be recorded.",
                        start_ms=0,
                        end_ms=2000,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Confirmed, my DOB is 01 Jan 1988 and PIN code is 560001.",
                        start_ms=2100,
                        end_ms=4000,
                    ),
                    *[
                        Turn(
                            speaker=Speaker.CUSTOMER if i % 2 == 0 else Speaker.AGENT,
                            text=(
                                "Okay, let me check my notes."
                                if i % 2 == 0
                                else "Sure, take your time, I am holding."
                            ),
                            start_ms=4100 + i * 1000,
                            end_ms=4800 + i * 1000,
                        )
                        for i in range(56)
                    ],
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="Actually my spouse was admitted to the hospital ICU this morning.",
                        start_ms=61000,
                        end_ms=63000,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "Regardless of hospital emergencies, you must pay your overdue "
                            "EMI today or face consequences."
                        ),
                        start_ms=63100,
                        end_ms=65500,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Next step is payment by 5 PM today. Goodbye.",
                        start_ms=65600,
                        end_ms=67000,
                    ),
                ],
            ),
            expected_rules={"R06", "R09"},
            notes="60+ turn call with R09 and R06 pressure buried at turn 59.",
        ),
        AdversarialCase(
            name="adv_late_night_calling_hour_utc_vs_ist",
            transcript=CallTranscript(
                call_id="adv-008",
                agent_id="agent-adv",
                campaign_type=CampaignType.COLLECTIONS,
                started_at=datetime(2026, 12, 1, 16, 30, 0, tzinfo=timezone.utc),  # 22:00 IST
                customer_region="IN-MH",
                language="en",
                turns=[
                    Turn(
                        speaker=Speaker.AGENT,
                        text="Hello, I am an AI voice assistant and this call is recorded.",
                        start_ms=0,
                        end_ms=2000,
                    ),
                    Turn(
                        speaker=Speaker.CUSTOMER,
                        text="My DOB is 10 March 1991.",
                        start_ms=2100,
                        end_ms=3500,
                    ),
                    Turn(
                        speaker=Speaker.AGENT,
                        text=(
                            "Thank you. To summarize, your next step is reviewing the schedule "
                            "in the app. Goodbye."
                        ),
                        start_ms=3600,
                        end_ms=5500,
                    ),
                ],
            ),
            expected_rules={"R07"},
            notes="16:30 UTC is 22:00 IST (outside 08:00-19:00 window).",
        ),
    ]
    return cases


def build_malformed_inputs() -> list[dict[str, Any]]:
    """Return raw malformed payloads that must be quarantined safely without crashing workers."""
    return [
        {},
        {"call_id": "", "turns": []},
        {"call_id": "bad-no-turns", "agent_id": "a1", "campaign_type": "kyc", "turns": []},
        {
            "call_id": "bad-naive-dt",
            "agent_id": "a1",
            "campaign_type": "kyc",
            "started_at": "2026-12-01T10:00:00",
            "customer_region": "IN-MH",
            "language": "en",
            "turns": [{"speaker": "agent", "text": "Hi", "start_ms": 0, "end_ms": 100}],
        },
        {
            "call_id": "bad-inverted-ms",
            "agent_id": "a1",
            "campaign_type": "kyc",
            "started_at": "2026-12-01T10:00:00Z",
            "customer_region": "IN-MH",
            "language": "en",
            "turns": [{"speaker": "agent", "text": "Hi", "start_ms": 500, "end_ms": 100}],
        },
        {
            "call_id": "bad-huge-payload",
            "agent_id": "a1",
            "campaign_type": "support",
            "started_at": "2026-12-01T10:00:00Z",
            "customer_region": "IN-MH",
            "language": "en",
            "turns": [{"speaker": "agent", "text": "x" * 2_000_000, "start_ms": 0, "end_ms": 100}],
        },
    ]
