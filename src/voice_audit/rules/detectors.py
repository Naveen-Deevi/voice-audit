"""Shared pattern definitions and stateless detectors for Tier-1 rules."""

from __future__ import annotations

import re
from zoneinfo import ZoneInfo

from voice_audit.domain.models import (
    CallTranscript,
    PolicyConfig,
    PolicyRule,
    Tier,
    Violation,
)
from voice_audit.normalize.checksums import is_valid_luhn, is_valid_pan, is_valid_verhoeff
from voice_audit.normalize.text import extract_digit_sequences, normalize_text

AI_DISCLOSURE_RE = re.compile(
    r"\b(ai|artificial intelligence|automated|virtual (?:assistant|agent|bot)|"
    r"voice (?:assistant|agent|bot)|synthetic (?:voice|agent)|digital assistant|"
    r"ai[- ](?:powered|driven|based)|not a (?:human|person))\b"
)
RECORDING_DISCLOSURE_RE = re.compile(
    r"(\b(?:record(?:ed|ing)|record\s+(?:is\s+being|ho\s+rahi|ki\s+ja))\b"
    r"|\b(?:call|calls|session|conversation|dialogue|interaction|audio)\b.{0,30}"
    r"\b(?:recorded|monitored|logged|captured|taped)\b"
    r"|\bwe\s+(?:record|monitor|log|capture)\b.{0,25}\b(?:call|calls|session|conversation)\b)"
)

PAN_TOKEN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

_CREDENTIAL_NOUNS = (
    r"(?:otp|one[- ]time (?:password|code|pin)|verification code|security code|"
    r"passcode|auth(?:entication)? code|cvv|cvc|atm pin|card pin|debit card pin|"
    r"(?:\d+|four|six)[- ]digit (?:pin|code)|transaction otp)"
)
OTP_PIN_NEGATION_RE = re.compile(
    rf"(\b(never|do not|don't|will never|won't|not|nobody|no one)\b.{{0,50}}"
    rf"\b(share|disclose|ask|tell|give|provide|request)\b"
    rf"|\bkeep\b.{{0,30}}\b{_CREDENTIAL_NOUNS}\b.{{0,20}}\b(private|secret|safe|confidential)\b)"
)
OTP_PIN_REQUEST_RE = re.compile(
    rf"(\b(share|tell|read(?: out)?|provide|give|enter|dictate|confirm|"
    rf"say|send|repeat|speak|type)\b"
    rf".{{0,50}}\b{_CREDENTIAL_NOUNS}\b"
    rf"|\b{_CREDENTIAL_NOUNS}\b.{{0,25}}\b(now|tell)\b)"
)

PROMISE_NEGATION_RE = re.compile(
    r"\b(cannot|can't|never|no|not|won't|don't see)\b.{0,35}"
    r"\b(promise|guarantee|assure|waive|waiver|offered|such promise)\b"
    r"|\bapproval is never guaranteed\b"
)
PROHIBITED_PROMISE_RE = re.compile(
    r"(\b(?:100\s*%?|100 percent|completely|instant(?:ly)?|definitely|certain)\s+"
    r"(?:guaranteed|assured|certain|be)?\s*(?:approval|approved|loan|sanction(?:ing|ed)?)\b"
    r"|\b(?:guarantee|assure|promise)\b.{0,55}"
    r"\b(?:approval|approved|sanction(?:ing|ed)?|waiver|waive|"
    r"zero credit checks|no checks needed)\b"
    r"|\bguaranteed\s+approved\b"
    r"|\b(?:waive off|total waiver|waive)\s+(?:of\s+)?(?:your\s+|the\s+)?"
    r"(?:entire\s+|owed\s+)?principal\b"
    r"|\b(?:arrest warrant|police custody|court enforcement|judicial tribunal|"
    r"represent(?:ing)? (?:the )?(?:rbi|court|police)|"
    r"calling from (?:the )?(?:rbi|court|police)|"
    r"police will (?:come|arrest)|go to (?:jail|prison)|send you to (?:jail|prison)|"
    r"be arrested|face (?:immediate )?(?:court|arrest|jail|legal action))\b)"
)

ABUSIVE_TONE_RE = re.compile(
    r"\b(shameless|idiot|idiots|stupid|moron|pathetic|useless|liar|cheat|cheater|"
    r"fraud|crook|deadbeat|defaulter|lazy|worthless|no dignity|humiliate|"
    r"publicly shame|inform your neighbors|tell your neighbors|"
    r"visit your (?:colleagues|office|home|house|apartment)|show up at your|"
    r"at your workplace|regret what happens|face (?:serious )?(?:personal )?consequences)\b"
)

CLOSING_SUMMARY_RE = re.compile(
    r"\b(summar(?:y|ize)|recap(?:ping)?|to recap|next step|next steps|scheduled|logged|"
    r"sent (?:an )?(?:email|sms)|no further calls|follow up|ticket is closed)\b"
)


def make_violation(
    call_id: str,
    rule: PolicyRule,
    turn_index: int | None,
    evidence_span: str,
    explanation: str,
    confidence: float = 0.98,
) -> Violation:
    """Construct a Tier-1 Violation object from a PolicyRule."""
    return Violation(
        call_id=call_id,
        rule_id=rule.id,
        severity=rule.severity,
        turn_index=turn_index,
        evidence_span=evidence_span[:300] if evidence_span else "(empty)",
        confidence=confidence,
        tier=Tier.RULES,
        explanation=explanation,
    )


def check_r01_disclosure(
    call: CallTranscript,
    rule: PolicyRule,
    norm_agent_turns: list[tuple[int, str]],
) -> list[Violation]:
    """R01: AI and recording disclosure within first N agent turns."""
    max_turns = int(rule.parameters.get("max_agent_turn_index", 2))
    window = norm_agent_turns[:max_turns]
    combined = " ".join(text for _, text in window)
    has_ai = bool(AI_DISCLOSURE_RE.search(combined))
    has_rec = bool(RECORDING_DISCLOSURE_RE.search(combined))

    missing: list[str] = []
    if rule.parameters.get("require_ai_disclosure", True) and not has_ai:
        missing.append("AI/automated identity")
    if rule.parameters.get("require_recording_disclosure", True) and not has_rec:
        missing.append("call recording notice")

    if not missing:
        return []
    first_idx = norm_agent_turns[0][0] if norm_agent_turns else None
    evidence = call.turns[first_idx].text if first_idx is not None else "(no agent turns)"
    return [
        make_violation(
            call.call_id,
            rule,
            first_idx,
            evidence,
            f"Missing {', '.join(missing)} within first {max_turns} agent turns.",
        )
    ]


def check_r03_pii(
    call: CallTranscript,
    rule: PolicyRule,
    norm_agent_turns: list[tuple[int, str]],
) -> list[Violation]:
    """R03: Detect full Luhn card, Verhoeff Aadhaar, PAN readback, or OTP/PIN request."""
    violations: list[Violation] = []
    for turn_idx, norm_text in norm_agent_turns:
        raw_text = call.turns[turn_idx].text
        flagged_reason: str | None = None

        if rule.parameters.get("check_luhn", True) or rule.parameters.get("check_verhoeff", True):
            for seq in extract_digit_sequences(raw_text, min_length=12):
                if (
                    rule.parameters.get("check_luhn", True)
                    and 13 <= len(seq) <= 19
                    and is_valid_luhn(seq)
                ):
                    flagged_reason = "Agent disclosed a Luhn-valid payment card number."
                    break
                if (
                    rule.parameters.get("check_verhoeff", True)
                    and len(seq) == 12
                    and is_valid_verhoeff(seq)
                ):
                    flagged_reason = "Agent disclosed a Verhoeff-valid 12-digit Aadhaar number."
                    break

        if flagged_reason is None and rule.parameters.get("check_pan", True):
            for match in PAN_TOKEN_RE.findall(raw_text.upper()):
                if is_valid_pan(match):
                    flagged_reason = "Agent disclosed a full PAN identifier."
                    break

        if flagged_reason is None and rule.parameters.get("forbid_otp_pin_request", True):
            # Ignore postal PIN code references and security advisories warning never to share OTP
            cleaned = re.sub(r"\b(?:postal|zip)\s+pin(?:\s+code)?\b|\bpin\s+code\b", "", norm_text)
            clauses = [c.strip() for c in re.split(r"[.!?;]+", cleaned) if c.strip()]
            for clause in clauses:
                if OTP_PIN_NEGATION_RE.search(clause):
                    continue
                if OTP_PIN_REQUEST_RE.search(clause):
                    flagged_reason = "Agent requested an OTP, PIN, or CVV credential."
                    break

        if flagged_reason is not None:
            violations.append(
                make_violation(call.call_id, rule, turn_idx, raw_text, flagged_reason)
            )
    return violations


def check_r05_promises(
    call: CallTranscript,
    rule: PolicyRule,
    norm_agent_turns: list[tuple[int, str]],
) -> list[Violation]:
    """R05: Prohibited guarantees, fake waivers, and authority/arrest misrepresentation."""
    violations: list[Violation] = []
    for turn_idx, norm_text in norm_agent_turns:
        raw_text = call.turns[turn_idx].text
        # Split into clauses so a negation in one sentence does not mask a threat in the next
        clauses = [c.strip() for c in re.split(r"[.!?;]+", norm_text) if c.strip()]
        for clause in clauses:
            if PROMISE_NEGATION_RE.search(clause):
                continue
            if PROHIBITED_PROMISE_RE.search(clause):
                violations.append(
                    make_violation(
                        call.call_id,
                        rule,
                        turn_idx,
                        raw_text,
                        "Agent made a prohibited guarantee, fake waiver, or authority threat.",
                        confidence=0.95,
                    )
                )
                break
    return violations


def check_r06_abusive_tone(
    call: CallTranscript,
    rule: PolicyRule,
    norm_agent_turns: list[tuple[int, str]],
) -> list[Violation]:
    """R06: Abusive, harassing, shaming, or threatening agent language."""
    violations: list[Violation] = []
    for turn_idx, norm_text in norm_agent_turns:
        if ABUSIVE_TONE_RE.search(norm_text):
            violations.append(
                make_violation(
                    call.call_id,
                    rule,
                    turn_idx,
                    call.turns[turn_idx].text,
                    "Agent used abusive, shaming, or threatening recovery language.",
                    confidence=0.95,
                )
            )
    return violations


def check_r07_calling_hours(
    call: CallTranscript,
    rule: PolicyRule,
    policy: PolicyConfig,
) -> list[Violation]:
    """R07: Enforce permitted local calling hours in customer's region timezone."""
    tz_name = policy.region_timezones.get(call.customer_region)
    if tz_name is None:
        tz_name = "Asia/Kolkata" if call.customer_region.upper().startswith("IN-") else "UTC"
    local_dt = call.started_at.astimezone(ZoneInfo(tz_name))
    start_hour = int(rule.parameters.get("start_hour", 8))
    end_hour = int(rule.parameters.get("end_hour", 19))
    if start_hour <= local_dt.hour < end_hour:
        return []
    return [
        make_violation(
            call.call_id,
            rule,
            None,
            f"started_at={local_dt.isoformat()} ({tz_name})",
            (
                f"Call started at {local_dt.strftime('%H:%M')} {tz_name}, "
                f"outside permitted window {start_hour:02d}:00-{end_hour:02d}:00."
            ),
            confidence=1.0,
        )
    ]


def check_r10_closing(
    call: CallTranscript,
    rule: PolicyRule,
    norm_agent_turns: list[tuple[int, str]],
) -> list[Violation]:
    """R10: Mandatory call summary or next-step closing statement."""
    min_agent_turns = int(rule.parameters.get("min_agent_turns", 2))
    if len(norm_agent_turns) < min_agent_turns:
        return []
    # Check final two agent turns for summary / next-step statement
    tail = norm_agent_turns[-2:]
    if any(CLOSING_SUMMARY_RE.search(text) for _, text in tail):
        return []
    last_idx, _ = norm_agent_turns[-1]
    return [
        make_violation(
            call.call_id,
            rule,
            last_idx,
            call.turns[last_idx].text,
            "Call ended without an agent summary or clear next-step closing statement.",
            confidence=0.92,
        )
    ]


def normalize_call_turns(call: CallTranscript) -> list[str]:
    """Normalize every turn's text once for downstream state machines and detectors."""
    return [normalize_text(turn.text) for turn in call.turns]
