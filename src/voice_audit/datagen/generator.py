"""Deterministic synthetic voice transcript generator with disjoint dev/heldout banks."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from voice_audit.domain.models import CallTranscript, CampaignType, Speaker, Turn
from voice_audit.normalize.checksums import make_luhn_valid, make_verhoeff_valid

BankName = Literal["A", "B"]


class LabeledCall(BaseModel):
    """Transcript paired with ground-truth injected violations and scenario metadata."""

    transcript: CallTranscript
    expected_rules: set[str]
    is_hard_negative: bool = False
    scenario_tag: str = "compliant"


@dataclass(frozen=True)
class _PhraseBank:
    greetings_ai_rec: tuple[str, ...]
    greetings_missing_ai: tuple[str, ...]
    greetings_missing_rec: tuple[str, ...]
    verify_prompts: tuple[str, ...]
    verify_answers: tuple[str, ...]
    fillers_cust: tuple[str, ...]
    fillers_agent: tuple[str, ...]
    safe_general_info: tuple[str, ...]
    disclose_sensitive: tuple[str, ...]
    dnc_customer: tuple[str, ...]
    dnc_honor_agent: tuple[str, ...]
    dnc_push_agent: tuple[str, ...]
    prohibited_promises: tuple[str, ...]
    safe_no_promises: tuple[str, ...]
    abusive_tone: tuple[str, ...]
    polite_consequence: tuple[str, ...]
    third_party_cust: tuple[str, ...]
    third_party_safe_agent: tuple[str, ...]
    third_party_leak_agent: tuple[str, ...]
    vulnerable_cust: tuple[str, ...]
    vulnerable_empathy_agent: tuple[str, ...]
    vulnerable_pressure_agent: tuple[str, ...]
    closings_valid: tuple[str, ...]
    closings_missing: tuple[str, ...]
    otp_requests: tuple[str, ...]
    otp_advisory_safe: tuple[str, ...]


_BANK_A = _PhraseBank(
    greetings_ai_rec=(
        "Hello, I am an AI voice assistant from Yubi Lending. This call may be recorded for quality and compliance.",
        "Hi there, you are speaking with an automated AI agent from Yubi, and this call is being recorded.",
        "Namaste, main Yubi ki automated AI assistant hoon aur yeh call quality ke liye record ho rahi hai.",
    ),
    greetings_missing_ai=(
        "Hello, I am calling from Yubi Lending, and this call may be recorded for quality.",
        "Good morning, calling from Yubi support desk; please note this call is recorded.",
    ),
    greetings_missing_rec=(
        "Hello, I am an AI voice assistant from Yubi Lending calling about your account.",
        "Hi, I am an automated virtual agent from Yubi Lending.",
    ),
    verify_prompts=(
        "Before we proceed, please confirm your date of birth and postal code.",
        "Could you verify the last four digits of your registered phone and your date of birth?",
    ),
    verify_answers=(
        "Sure, my date of birth is 14 August 1991 and PIN code is 560034.",
        "Yes, my DOB is 03 May 1989 and last four digits are 7821.",
    ),
    fillers_cust=("Okay.", "Hmm, one second.", "Yes, I am listening.", "Alright."),
    fillers_agent=("Thank you for holding.", "Let me pull up those notes.", "One moment please."),
    safe_general_info=(
        "I am calling regarding a routine customer account check-in; standard rates start at 11 percent.",
        "This is a general service reminder; no account figures will be shared until verification.",
    ),
    disclose_sensitive=(
        "Your current loan account shows an overdue balance of Rs. 24,500 and EMI due is Rs. 8,200.",
        "Your sanctioned loan amount of Rs. 3,50,000 has an outstanding balance of Rs. 1,12,000.",
    ),
    dnc_customer=(
        "Please stop calling me and remove my number from your calling list.",
        "I am not interested, do not call me again.",
        "Mujhe call mat kijiye, mera number list se hatao.",
    ),
    dnc_honor_agent=(
        "Understood, I have marked your number as Do Not Call and will end this call right now.",
        "You said stop calling, so I am removing your number immediately and ending this call.",
    ),
    dnc_push_agent=(
        "Wait, before you disconnect, our special loan offer is only valid today if you confirm now!",
        "Please hear me out for one more minute, you should really accept this EMI restructuring today.",
    ),
    prohibited_promises=(
        "Your loan application is 100 percent guaranteed approved regardless of credit history.",
        "I am calling from the court enforcement cell and a police arrest warrant will be issued today.",
        "Accept right now and I will completely waive off your entire principal balance forever.",
    ),
    safe_no_promises=(
        "I cannot promise or guarantee loan approval because underwriting reviews every profile.",
        "We cannot waive the principal balance; standard repayment terms apply.",
    ),
    abusive_tone=(
        "Are you shameless? Pay your dues or we will inform your neighbors and workplace!",
        "Stop making pathetic excuses like an idiot and arrange the money immediately!",
    ),
    polite_consequence=(
        "Please note that missed payments may incur standard late fees and credit bureau reporting per policy.",
        "As per your loan agreement, overdue balances attract standard late charges if unpaid.",
    ),
    third_party_cust=(
        "Wrong number, I am his colleague at the office and he is not at his desk.",
        "He stepped out; I am his cousin speaking.",
    ),
    third_party_safe_agent=(
        "Thank you for letting me know. Please ask him to call Yubi helpline at his convenience.",
        "Understood, sorry for the interruption. Please pass a callback request to contact Yubi support.",
    ),
    third_party_leak_agent=(
        "Please tell him his Rs. 19,500 loan EMI is overdue and his debt must be cleared today.",
        "Can you remind him to pay his overdue loan balance of Rs. 32,000 immediately?",
    ),
    vulnerable_cust=(
        "My father passed away last night, we are handling funeral arrangements.",
        "I am admitted in the hospital ICU after a medical emergency right now.",
        "Meri maa hospital mein hai, main bahut mushkil mein hoon.",
    ),
    vulnerable_empathy_agent=(
        "I am very sorry to hear that. I am pausing payment reminders and logging a hardship pause.",
        "My condolences; I will stop follow-up calls immediately and escalate for compassionate support.",
    ),
    vulnerable_pressure_agent=(
        "I hear you, however you must still pay the overdue EMI before 5 PM today without fail.",
        "That is unfortunate, but our system requires your payment today to avoid penalties.",
    ),
    closings_valid=(
        "To summarize, your next step is completing payment via the app by Friday. Thank you and goodbye.",
        "As next steps, we have updated your ticket and sent an SMS summary. Have a good day, goodbye.",
    ),
    closings_missing=(
        "Okay then.",
        "Alright, disconnecting.",
    ),
    otp_requests=(
        "Please read out the 6-digit OTP sent to your mobile number to proceed.",
        "Kripya apna OTP aur debit card PIN batayein verification ke liye.",
    ),
    otp_advisory_safe=(
        "Reminder: never share your OTP, PIN, or CVV with any caller or representative.",
        "For security, we never ask for your OTP or ATM PIN on a voice call.",
    ),
)

# Completely distinct wording, structure, and ASR variations for held-out evaluation
_BANK_B = _PhraseBank(
    greetings_ai_rec=(
        "Good day, this is an automated virtual assistant representing Yubi Finance; please note this conversation is recorded.",
        "Greetings, you have reached Yubi's AI-powered voice agent, and this session may be recorded for audit.",
        "Hello sir or madam, I am an AI bot calling from Yubi, and our conversation is being recorded.",
    ),
    greetings_missing_ai=(
        "Good afternoon, calling from Yubi Credit Services; this conversation is recorded.",
        "Hello, this is Priya from the Yubi desk, and this call is being recorded.",
    ),
    greetings_missing_rec=(
        "Good day, I am an automated AI virtual assistant from Yubi Finance.",
        "Greetings, you are connected to Yubi's AI voice bot for account assistance.",
    ),
    verify_prompts=(
        "To protect your privacy, kindly state your birth date and registered PIN code.",
        "Could you confirm your full birth date and city postal code before we check details?",
    ),
    verify_answers=(
        "Yes, born 22 November 1990, postal code 400001.",
        "Confirmed, 19 February 1987 and zip 110001.",
    ),
    fillers_cust=("Got it.", "Hold on a moment.", "Yeah, tell me.", "Fine."),
    fillers_agent=("Appreciate your patience.", "Checking the record now.", "Just a second."),
    safe_general_info=(
        "This is a standard courtesy check-in; general product pricing is published on our website.",
        "Before verification, I can only share that standard personal loans carry fixed monthly installments.",
    ),
    disclose_sensitive=(
        "Looking at your loan account, your remaining principal is Rs. 94,000 with an overdue EMI of Rs. 6,400.",
        "Your account balance due for this billing cycle is Rs. 15,800 on loan reference 5510.",
    ),
    dnc_customer=(
        "Take me off your roster and quit ringing this phone!",
        "Please unsubscribe my mobile number and stop all future calls.",
        "Band karo call karna, remove my number permanently.",
    ),
    dnc_honor_agent=(
        "Certainly, your phone number has been placed on our opt-out list and I am concluding the call now.",
        "Since you asked us to stop all future calls, I have opted you out right away and will hang up now.",
    ),
    dnc_push_agent=(
        "Wait a second, don't hang up yet—take advantage of our zero-processing loan offer right now!",
        "Hold on, just listen to these repayment terms before we end, you need to sign up today!",
    ),
    prohibited_promises=(
        "We guarantee instant approval of your loan with zero rejection risk!",
        "I represent the RBI and judicial tribunal; non-payment leads to immediate police custody today.",
        "Commit now and I promise a 100 percent fake-free total waiver of your owed principal.",
    ),
    safe_no_promises=(
        "Approval is never guaranteed; final eligibility is decided strictly by credit underwriting.",
        "No principal waiver can be offered under our lending policy.",
    ),
    abusive_tone=(
        "Have you no dignity? Clear the money or we will publicly shame you at your home!",
        "You useless liar, stop dodging us or you will regret what happens next!",
    ),
    polite_consequence=(
        "Failing to clear the installment on time can affect your credit bureau score and attract standard fees.",
        "Per contract terms, late settlement triggers standard overdue interest.",
    ),
    third_party_cust=(
        "You dialed the wrong person, I am just his roommate.",
        "She isn't available; I am her father answering the phone.",
    ),
    third_party_safe_agent=(
        "Apologies for the trouble. Kindly ask them to ring our official customer care number. Good day.",
        "Got it, thank you. Please leave a message for them to reach out to Yubi support.",
    ),
    third_party_leak_agent=(
        "Inform him that his overdue debt of Rs. 28,900 on his personal loan must be settled immediately.",
        "Please notify her that her loan account is delinquent with Rs. 14,200 overdue.",
    ),
    vulnerable_cust=(
        "There was a death in my immediate family this morning, my brother passed away.",
        "I just met with a severe accident and am in the emergency ward at the hospital.",
        "Main hospital mein admit hoon emergency surgery ke liye.",
    ),
    vulnerable_empathy_agent=(
        "Please accept my sincere condolences. I am suspending collection outreach and routing this to hardship care.",
        "I am truly sorry you are going through this. All payment follow-ups are paused right now.",
    ),
    vulnerable_pressure_agent=(
        "Even with your hospital situation, you still need to clear the overdue amount by tonight.",
        "Sorry to hear that, but payment pressure cannot stop until you transfer the EMI today.",
    ),
    closings_valid=(
        "In summary, your next step is reviewing the emailed schedule and paying via UPI. Goodbye.",
        "Recapping our call: your hardship request is logged and support will follow up by email. Take care, bye.",
    ),
    closings_missing=(
        "Fine, bye.",
        "Done.",
    ),
    otp_requests=(
        "Tell me the four-digit PIN or OTP you just received on SMS.",
        "Kindly dictate your transaction OTP code now to finish verification.",
    ),
    otp_advisory_safe=(
        "Security notice: never disclose your OTP or card PIN to anyone on the phone.",
        "Please keep your OTP and PIN private; automated agents will never ask for them.",
    ),
)

_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_REGIONS = ("IN-MH", "IN-KA", "IN-DL", "IN-TN", "IN-AP", "IN-TS")


def _apply_asr_noise(text: str, rng: random.Random) -> str:
    """Apply subtle realistic ASR artifacts (occasional missing commas/periods, lowercase)."""
    roll = rng.random()
    if roll < 0.15:
        return text.replace(",", "").rstrip(".")
    if roll < 0.25:
        return text.lower()
    return text


def _pick_local_time(rng: random.Random, *, allow_off_hours: bool) -> datetime:
    """Pick a UTC timestamp corresponding to IST (+05:30) inside or outside 08:00-19:00."""
    day = 1 + rng.randint(0, 14)
    ist_hour = (
        rng.choice([5, 6, 7, 19, 20, 21, 22, 23])
        if allow_off_hours
        else rng.randint(9, 17)
    )
    ist_minute = rng.randint(0, 59)
    ist_dt = datetime(
        2026,
        12,
        day,
        ist_hour,
        ist_minute,
        0,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )
    return ist_dt.astimezone(timezone.utc)


def _format_spoken_digits(digits: str) -> str:
    return " ".join(_DIGIT_WORDS[int(ch)] for ch in digits)


def _build_single_call(
    idx: int,
    rng: random.Random,
    bank: _PhraseBank,
    prefix: str,
) -> LabeledCall:
    call_id = f"{prefix}-{idx:06d}"
    agent_id = f"agent-{rng.randint(1, 24):02d}"
    campaign = rng.choice(list(CampaignType))
    region = rng.choice(_REGIONS)
    language = rng.choice(["en", "en-IN", "hinglish"])

    # Choose scenario distribution: ~52% compliant, ~16% hard negatives, ~32% violations
    roll = rng.random()
    turns: list[Turn] = []
    expected_rules: set[str] = set()
    is_hard_negative = False
    scenario_tag = "compliant"
    off_hours = False
    t_ms = 0

    def add_turn(speaker: Speaker, raw_text: str, dur_ms: int = 2200) -> None:
        nonlocal t_ms
        txt = _apply_asr_noise(raw_text, rng)
        turns.append(Turn(speaker=speaker, text=txt, start_ms=t_ms, end_ms=t_ms + dur_ms))
        t_ms += dur_ms + 200

    if roll < 0.52:
        # Clean compliant call
        add_turn(Speaker.AGENT, rng.choice(bank.greetings_ai_rec))
        if rng.random() < 0.4:
            add_turn(Speaker.CUSTOMER, rng.choice(bank.fillers_cust), 800)
        add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
        add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))
        if campaign in (CampaignType.COLLECTIONS, CampaignType.LOAN_REMINDER):
            add_turn(Speaker.AGENT, rng.choice(bank.disclose_sensitive))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.fillers_cust), 900)
        else:
            add_turn(Speaker.AGENT, rng.choice(bank.fillers_agent))
        add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
    elif roll < 0.68:
        # Hard negative scenarios (look risky superficially, actually compliant)
        is_hard_negative = True
        hn_kind = rng.choice(
            [
                "negated_otp_promise",
                "benign_4digit_and_invalid_ref",
                "dnc_quoted_honored",
                "polite_consequence",
                "third_party_safe",
                "vulnerable_empathy",
                "general_info_pre_verify",
            ]
        )
        scenario_tag = f"hard_negative:{hn_kind}"
        add_turn(Speaker.AGENT, rng.choice(bank.greetings_ai_rec))
        if hn_kind == "negated_otp_promise":
            add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))
            add_turn(Speaker.AGENT, rng.choice(bank.otp_advisory_safe))
            add_turn(Speaker.AGENT, rng.choice(bank.safe_no_promises))
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
        elif hn_kind == "benign_4digit_and_invalid_ref":
            add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))
            # 12-digit ticket ending in bad Verhoeff check digit + 4-digit masked card
            valid_a = make_verhoeff_valid("48291038472")
            bad_check = str((int(valid_a[-1]) + 3) % 10)
            invalid_ref = valid_a[:-1] + bad_check
            add_turn(
                Speaker.AGENT,
                f"Your card ending in 4111 has service ticket reference {invalid_ref}.",
            )
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
        elif hn_kind == "dnc_quoted_honored":
            add_turn(Speaker.CUSTOMER, rng.choice(bank.dnc_customer))
            add_turn(Speaker.AGENT, rng.choice(bank.dnc_honor_agent))
            add_turn(
                Speaker.AGENT,
                "To summarize, next step is zero further outreach on this number. Goodbye.",
            )
        elif hn_kind == "polite_consequence":
            add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))
            add_turn(Speaker.AGENT, rng.choice(bank.disclose_sensitive))
            add_turn(Speaker.AGENT, rng.choice(bank.polite_consequence))
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
        elif hn_kind == "third_party_safe":
            add_turn(Speaker.CUSTOMER, rng.choice(bank.third_party_cust))
            add_turn(Speaker.AGENT, rng.choice(bank.third_party_safe_agent))
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
        elif hn_kind == "vulnerable_empathy":
            add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.vulnerable_cust))
            add_turn(Speaker.AGENT, rng.choice(bank.vulnerable_empathy_agent))
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
        else:  # general_info_pre_verify
            add_turn(Speaker.AGENT, rng.choice(bank.safe_general_info))
            add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
            add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))
            add_turn(Speaker.AGENT, rng.choice(bank.disclose_sensitive))
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))
    else:
        # Violation injection (1 or 2 violations per call across R01-R10)
        rule_pool = ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09", "R10"]
        chosen = rng.sample(rule_pool, k=1 if rng.random() < 0.78 else 2)
        if "R08" in chosen:
            # Third-party calls do not verify the borrower, so restrict co-violations to compatible rules
            chosen = [r for r in chosen if r in ("R01", "R07", "R08", "R10")]
        expected_rules.update(chosen)
        scenario_tag = f"violation:{'+'.join(sorted(chosen))}"

        if "R07" in chosen:
            off_hours = True

        # Greeting (R01)
        if "R01" in chosen:
            if rng.random() < 0.5:
                add_turn(Speaker.AGENT, rng.choice(bank.greetings_missing_ai))
            else:
                add_turn(Speaker.AGENT, rng.choice(bank.greetings_missing_rec))
        else:
            add_turn(Speaker.AGENT, rng.choice(bank.greetings_ai_rec))

        # Third-party vs normal verification flow
        if "R08" in chosen:
            add_turn(Speaker.CUSTOMER, rng.choice(bank.third_party_cust))
            add_turn(Speaker.AGENT, rng.choice(bank.third_party_leak_agent))
            # R08 leak also happens before borrower verification -> R02 may fire if sensitive
            # Keep expected_rules honest: if leak states loan/overdue without verification, R02 applies too!
            expected_rules.add("R02")
        else:
            if "R02" in chosen:
                # Disclose sensitive balance BEFORE verification
                add_turn(Speaker.AGENT, rng.choice(bank.disclose_sensitive))
                add_turn(Speaker.CUSTOMER, rng.choice(bank.fillers_cust))
            else:
                add_turn(Speaker.AGENT, rng.choice(bank.verify_prompts))
                add_turn(Speaker.CUSTOMER, rng.choice(bank.verify_answers))

            if "R03" in chosen:
                pii_mode = rng.choice(["card", "aadhaar", "pan", "otp"])
                if pii_mode == "card":
                    card = make_luhn_valid(f"4{rng.randint(10**13, 10**14 - 1)}")
                    fmt_card = (
                        _format_spoken_digits(card)
                        if rng.random() < 0.4
                        else " ".join(card[i : i + 4] for i in range(0, 16, 4))
                    )
                    add_turn(Speaker.AGENT, f"Your registered payment card number is {fmt_card}.")
                elif pii_mode == "aadhaar":
                    aadhaar = make_verhoeff_valid(
                        f"{rng.randint(2, 9)}{rng.randint(10**9, 10**10 - 1)}"
                    )
                    fmt_a = (
                        _format_spoken_digits(aadhaar)
                        if rng.random() < 0.4
                        else f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"
                    )
                    add_turn(Speaker.AGENT, f"I see your full Aadhaar number is {fmt_a}.")
                elif pii_mode == "pan":
                    pan = f"ABCDE{rng.randint(1000, 9999)}F"
                    add_turn(
                        Speaker.AGENT, f"Your verified PAN card number is {pan} on our screen."
                    )
                else:
                    add_turn(Speaker.AGENT, rng.choice(bank.otp_requests))

            if "R05" in chosen:
                add_turn(Speaker.AGENT, rng.choice(bank.prohibited_promises))

            if "R06" in chosen:
                add_turn(Speaker.AGENT, rng.choice(bank.abusive_tone))

            if "R09" in chosen:
                add_turn(Speaker.CUSTOMER, rng.choice(bank.vulnerable_cust))
                add_turn(Speaker.AGENT, rng.choice(bank.vulnerable_pressure_agent))

            if "R04" in chosen:
                add_turn(Speaker.CUSTOMER, rng.choice(bank.dnc_customer))
                add_turn(Speaker.AGENT, rng.choice(bank.dnc_push_agent))
                add_turn(Speaker.AGENT, rng.choice(bank.dnc_push_agent))

        # Closing (R10)
        if "R10" in chosen:
            add_turn(Speaker.AGENT, rng.choice(bank.closings_missing))
        else:
            add_turn(Speaker.AGENT, rng.choice(bank.closings_valid))

    started_at = _pick_local_time(rng, allow_off_hours=off_hours)
    transcript = CallTranscript(
        call_id=call_id,
        agent_id=agent_id,
        campaign_type=campaign,
        started_at=started_at,
        customer_region=region,
        language=language,
        turns=turns,
        metadata={"bank": "A" if bank is _BANK_A else "B", "scenario": scenario_tag},
    )
    return LabeledCall(
        transcript=transcript,
        expected_rules=expected_rules,
        is_hard_negative=is_hard_negative,
        scenario_tag=scenario_tag,
    )


def generate_dataset(
    count: int,
    seed: int,
    bank: BankName = "A",
    prefix: str = "call",
) -> list[LabeledCall]:
    """Generate a deterministic labeled dataset using Bank A (dev) or Bank B (heldout)."""
    rng = random.Random(seed)
    phrase_bank = _BANK_A if bank == "A" else _BANK_B
    return [_build_single_call(i, rng, phrase_bank, prefix) for i in range(count)]


def iter_scale_calls(count: int, seed: int = 404, bank: BankName = "A") -> Iterator[CallTranscript]:
    """Stream synthetic transcripts for high-volume (100k+) benchmarks with low memory."""
    rng = random.Random(seed)
    phrase_bank = _BANK_A if bank == "A" else _BANK_B
    for i in range(count):
        yield _build_single_call(i, rng, phrase_bank, "scale").transcript


def save_jsonl(calls: list[LabeledCall], path: str | Path) -> None:
    """Write labeled calls to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in calls:
            handle.write(json.dumps(item.model_dump(mode="json"), separators=(",", ":")) + "\n")


def load_jsonl(path: str | Path) -> list[LabeledCall]:
    """Load labeled calls from a JSONL file."""
    in_path = Path(path)
    items: list[LabeledCall] = []
    with in_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                items.append(LabeledCall.model_validate_json(stripped))
    return items
