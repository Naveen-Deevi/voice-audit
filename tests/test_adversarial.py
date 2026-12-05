"""Adversarial suite and out-of-sample heldout Tier-1 evaluation tests."""

from __future__ import annotations

from voice_audit.datagen.adversarial import build_adversarial_dataset
from voice_audit.datagen.generator import generate_dataset
from voice_audit.domain.models import PolicyConfig
from voice_audit.rules.engine import Tier1RulesEngine


def test_adversarial_suite_exact_match(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)
    for case in build_adversarial_dataset():
        detected = {v.rule_id for v in engine.evaluate(case.transcript)}
        assert detected == case.expected_rules, (
            f"Adversarial case {case.name} mismatch: detected={detected}, "
            f"expected={case.expected_rules} ({case.notes})"
        )


def test_tier1_generalizes_to_disjoint_heldout_bank_b(default_policy: PolicyConfig) -> None:
    engine = Tier1RulesEngine(default_policy)
    heldout = generate_dataset(500, seed=202, bank="B", prefix="heldout-test")

    tp = {f"R{i:02d}": 0 for i in range(1, 11)}
    fn = {f"R{i:02d}": 0 for i in range(1, 11)}
    fp = {f"R{i:02d}": 0 for i in range(1, 11)}

    for item in heldout:
        predicted = {v.rule_id for v in engine.evaluate(item.transcript)}
        for rule_id in tp:
            in_exp = rule_id in item.expected_rules
            in_pred = rule_id in predicted
            if in_exp and in_pred:
                tp[rule_id] += 1
            elif in_exp and not in_pred:
                fn[rule_id] += 1
            elif not in_exp and in_pred:
                fp[rule_id] += 1

    # Critical rules (R01-R04) must achieve >= 95% recall and >= 95% precision on unseen Bank B
    for crit in ("R01", "R02", "R03", "R04"):
        recall = tp[crit] / max(1, tp[crit] + fn[crit])
        precision = tp[crit] / max(1, tp[crit] + fp[crit])
        assert recall >= 0.95, f"Critical {crit} heldout recall too low: {recall:.3f}"
        assert precision >= 0.95, f"Critical {crit} heldout precision too low: {precision:.3f}"
