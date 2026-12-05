"""Pure deterministic Tier-1 rule engine."""

from __future__ import annotations

from voice_audit.domain.models import CallTranscript, PolicyConfig, Speaker, Violation
from voice_audit.rules.detectors import (
    check_r01_disclosure,
    check_r03_pii,
    check_r05_promises,
    check_r06_abusive_tone,
    check_r07_calling_hours,
    check_r10_closing,
    normalize_call_turns,
)
from voice_audit.rules.state_machine import run_sequence_state_machines


class Tier1RulesEngine:
    """Stateless deterministic rules evaluator parameterized by PolicyConfig."""

    def __init__(self, policy: PolicyConfig) -> None:
        self.policy = policy

    def evaluate(self, call: CallTranscript) -> list[Violation]:
        """Evaluate all enabled Tier-1 rules on a transcript deterministically."""
        norm_turns = normalize_call_turns(call)
        norm_agent_turns = [
            (idx, norm_turns[idx])
            for idx, turn in enumerate(call.turns)
            if turn.speaker == Speaker.AGENT
        ]

        violations: list[Violation] = []

        r01 = self.policy.get_rule("R01")
        if r01 and r01.enabled:
            violations.extend(check_r01_disclosure(call, r01, norm_agent_turns))

        r03 = self.policy.get_rule("R03")
        if r03 and r03.enabled:
            violations.extend(check_r03_pii(call, r03, norm_agent_turns))

        r05 = self.policy.get_rule("R05")
        if r05 and r05.enabled:
            violations.extend(check_r05_promises(call, r05, norm_agent_turns))

        r06 = self.policy.get_rule("R06")
        if r06 and r06.enabled:
            violations.extend(check_r06_abusive_tone(call, r06, norm_agent_turns))

        r07 = self.policy.get_rule("R07")
        if r07 and r07.enabled:
            violations.extend(check_r07_calling_hours(call, r07, self.policy))

        r10 = self.policy.get_rule("R10")
        if r10 and r10.enabled:
            violations.extend(check_r10_closing(call, r10, norm_agent_turns))

        violations.extend(
            run_sequence_state_machines(
                call,
                norm_turns,
                r02_rule=self.policy.get_rule("R02"),
                r04_rule=self.policy.get_rule("R04"),
                r08_rule=self.policy.get_rule("R08"),
                r09_rule=self.policy.get_rule("R09"),
            )
        )

        # Deterministic sort order by rule_id, then turn_index
        violations.sort(key=lambda v: (v.rule_id, -1 if v.turn_index is None else v.turn_index))
        return violations
