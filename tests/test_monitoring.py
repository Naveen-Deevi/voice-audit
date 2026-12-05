"""Tests for Wilson confidence intervals, sample-size calculator, and PSI/KS drift alerts."""

from __future__ import annotations

from voice_audit.monitoring.stats import (
    compute_ks_statistic,
    compute_psi,
    evaluate_drift,
    required_sample_size_for_miss_rate,
    wilson_confidence_interval,
)


def test_wilson_ci_and_sample_size() -> None:
    p, lo, hi = wilson_confidence_interval(0, 100)
    assert p == 0.0
    assert 0.0 <= lo <= p <= hi < 0.05

    p2, lo2, hi2 = wilson_confidence_interval(25, 100)
    assert p2 == 0.25
    assert 0.17 < lo2 < 0.25 < hi2 < 0.35

    n = required_sample_size_for_miss_rate(0.02, 0.01)
    assert 700 <= n <= 800


def test_psi_ks_and_drift_alerts() -> None:
    baseline = [0.05 + (i % 10) * 0.01 for i in range(200)]
    no_shift = list(baseline)
    assert compute_psi(baseline, no_shift) < 0.01
    assert (
        evaluate_drift(
            baseline,
            no_shift,
            baseline_flag_rate=0.30,
            current_flag_rate=0.31,
        )
        == []
    )

    shifted = [0.75 + (i % 10) * 0.02 for i in range(200)]
    psi = compute_psi(baseline, shifted)
    ks_stat, ks_p = compute_ks_statistic(baseline, shifted)
    assert psi > 0.25
    assert ks_stat > 0.8 and ks_p < 0.001

    alerts = evaluate_drift(
        baseline,
        shifted,
        baseline_flag_rate=0.30,
        current_flag_rate=0.60,
    )
    metrics = {a.metric for a in alerts}
    assert {"ml_score_psi", "ml_score_ks", "flag_rate_delta"}.issubset(metrics)
