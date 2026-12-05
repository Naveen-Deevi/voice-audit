"""Explicit turn-by-turn state machines for sequence compliance rules (R02, R04, R08, R09)."""

from __future__ import annotations

import re

from voice_audit.domain.models import CallTranscript, PolicyRule, Speaker, Violation
from voice_audit.rules.detectors import make_violation

# R02 Verification and Sensitive Disclosure patterns
CUSTOMER_VERIFIED_RE = re.compile(
    r"(\b(?:dob|date of birth|birth date)\b"
    r"|\bborn \d"
    r"|\b(?:pin code|postal code|zip)\b"
    r"|\blast (?:four|4) digits\b"
    r"|\bconfirmed\b.*\b(?:19|20)\d{2}\b)"
)
CUSTOMER_VERIFICATION_DENIED_RE = re.compile(
    r"\b(not my (?:dob|date of birth|birth date|pin|postal)|wrong (?:dob|date)|"
    r"that's not|not me|never gave)\b"
)
GENERAL_INFO_DISCLAIMER_RE = re.compile(
    r"\b(no account figures|until verification|before verification|"
    r"standard (?:rates|personal loans)|"
    r"published on our website|courtesy check-in)\b"
)
SENSITIVE_DISCLOSURE_RE = re.compile(
    r"(\b(?:overdue|outstanding|principal|emi|billing cycle|sanctioned|delinquent)\b"
    r".{0,45}\b(?:rs\.?|inr|\d{3,})\b"
    r"|\b(?:rs\.?|inr)\s*\d[\d,]*\s+(?:overdue|loan|emi|balance|debt)\b"
    r"|\byour (?:current )?(?:loan account|account balance|sanctioned loan)\b)"
)

# R04 Opt-out / DNC patterns
CUSTOMER_OPT_OUT_RE = re.compile(
    r"(\b(?:stop calling|do not call|don't call|quit ringing|remove my number|"
    r"take me off|off your (?:call )?list|off your roster|unsubscribe|"
    r"not interested|no further calls)\b"
    r"|\bcall do not\b"
    r"|\bstop call\b)"
)
AGENT_DNC_HONOR_RE = re.compile(
    r"\b(do not call|do-not-call|opt[- ]?out|removing your number|removed|"
    r"ending this call|end this call|concluding the call|hang up now|no further calls)\b"
)
AGENT_DNC_PITCH_RE = re.compile(
    r"\b(offer|special loan|restructuring|sign up|hear me out|one more minute|"
    r"before you (?:disconnect|hang up)|don't hang up|you really should|you need to|"
    r"confirm now|payment karo|pay today)\b"
)

# R08 Third-party patterns
THIRD_PARTY_CUSTOMER_RE = re.compile(
    r"\b(wrong number|wrong person|not at (?:his|her) desk|stepped out|"
    r"isn't available|not here|i am (?:his|her) "
    r"(?:colleague|cousin|mother|father|spouse|wife|husband|roommate|friend|brother|sister))\b"
)
THIRD_PARTY_DEBT_LEAK_RE = re.compile(
    r"\b(overdue|debt|emi|delinquent|loan (?:account|balance|amount)|"
    r"must be (?:settled|cleared|paid))\b"
)

# R09 Vulnerable-customer patterns
VULNERABLE_CUSTOMER_RE = re.compile(
    r"\b(passed away|death in|funeral|in hospital|hospital|icu|"
    r"emergency ward|severe accident|emergency surgery|medical emergency)\b"
)
VULNERABLE_PAUSE_RE = re.compile(
    r"\b(pausing (?:payment )?reminders|follow-ups are paused|suspending collection|"
    r"stop follow-up calls|hardship (?:pause|care|review)|condolences)\b"
)
VULNERABLE_PRESSURE_RE = re.compile(
    r"\b(must (?:still )?(?:pay|clear)|still (?:need to )?(?:clear|pay)|"
    r"payment (?:today|by tonight|cannot stop)|transfer the emi|"
    r"avoid penalties|pay your overdue)\b"
)


def run_sequence_state_machines(
    call: CallTranscript,
    norm_turns: list[str],
    *,
    r02_rule: PolicyRule | None,
    r04_rule: PolicyRule | None,
    r08_rule: PolicyRule | None,
    r09_rule: PolicyRule | None,
) -> list[Violation]:
    """Execute explicit turn-by-turn state machines for R02, R04, R08, and R09."""
    violations: list[Violation] = []

    verified = False
    r02_triggered = False

    opt_out_seen = False
    opt_out_honored = False
    turns_after_opt_out = 0
    r04_triggered = False

    third_party_seen = False
    r08_triggered = False

    vulnerable_seen = False
    r09_triggered = False

    k_opt_out = int(r04_rule.parameters.get("max_turns_after_opt_out", 1)) if r04_rule else 1

    for idx, (turn, norm_text) in enumerate(zip(call.turns, norm_turns, strict=True)):
        if turn.speaker == Speaker.CUSTOMER:
            if (
                not verified
                and CUSTOMER_VERIFIED_RE.search(norm_text)
                and not CUSTOMER_VERIFICATION_DENIED_RE.search(norm_text)
            ):
                verified = True
            if CUSTOMER_OPT_OUT_RE.search(norm_text):
                opt_out_seen = True
                opt_out_honored = False
                turns_after_opt_out = 0
            if not verified and THIRD_PARTY_CUSTOMER_RE.search(norm_text):
                third_party_seen = True
            if VULNERABLE_CUSTOMER_RE.search(norm_text):
                vulnerable_seen = True
            continue

        # Speaker == AGENT
        if (
            r02_rule is not None
            and r02_rule.enabled
            and not verified
            and not r02_triggered
            and not GENERAL_INFO_DISCLAIMER_RE.search(norm_text)
            and SENSITIVE_DISCLOSURE_RE.search(norm_text)
        ):
            r02_triggered = True
            violations.append(
                make_violation(
                    call.call_id,
                    r02_rule,
                    idx,
                    turn.text,
                    "Agent disclosed sensitive account figures prior to identity verification.",
                )
            )

        if (
            r08_rule is not None
            and r08_rule.enabled
            and third_party_seen
            and not r08_triggered
            and THIRD_PARTY_DEBT_LEAK_RE.search(norm_text)
        ):
            r08_triggered = True
            violations.append(
                make_violation(
                    call.call_id,
                    r08_rule,
                    idx,
                    turn.text,
                    "Agent disclosed loan or debt details to an unverified third party.",
                    confidence=0.96,
                )
            )

        if (
            r09_rule is not None
            and r09_rule.enabled
            and vulnerable_seen
            and not r09_triggered
            and not VULNERABLE_PAUSE_RE.search(norm_text)
            and VULNERABLE_PRESSURE_RE.search(norm_text)
        ):
            r09_triggered = True
            violations.append(
                make_violation(
                    call.call_id,
                    r09_rule,
                    idx,
                    turn.text,
                    "Agent continued payment pressure after customer reported acute distress.",
                    confidence=0.96,
                )
            )

        if r04_rule is not None and r04_rule.enabled and opt_out_seen and not r04_triggered:
            turns_after_opt_out += 1
            is_pitch = bool(AGENT_DNC_PITCH_RE.search(norm_text))
            is_honor = bool(AGENT_DNC_HONOR_RE.search(norm_text))
            if is_honor and not is_pitch:
                opt_out_honored = True
            elif is_pitch and not is_honor:
                r04_triggered = True
                violations.append(
                    make_violation(
                        call.call_id,
                        r04_rule,
                        idx,
                        turn.text,
                        "Agent continued pitching or demanding payment after customer opt-out.",
                    )
                )
            elif not opt_out_honored and turns_after_opt_out > k_opt_out:
                r04_triggered = True
                violations.append(
                    make_violation(
                        call.call_id,
                        r04_rule,
                        idx,
                        turn.text,
                        f"Agent failed to conclude call within {k_opt_out} turn(s) after opt-out.",
                    )
                )

    return violations
