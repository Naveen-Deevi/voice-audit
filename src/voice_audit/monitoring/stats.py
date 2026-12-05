"""Wilson confidence intervals, sample-size sizing, calibration ECE, and PSI/KS drift checks."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel
from scipy import stats


class DriftAlert(BaseModel):
    """Structured drift alert emitted by statistical monitoring."""

    metric: str
    severity: str
    value: float
    threshold: float
    message: str


def wilson_confidence_interval(
    successes: int,
    total: int,
    *,
    z: float = 1.96,
) -> tuple[float, float, float]:
    """Compute (point_estimate, lower_bound, upper_bound) using Wilson score interval."""
    if total <= 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return (round(p, 6), round(lower, 6), round(upper, 6))


def required_sample_size_for_miss_rate(
    expected_miss_rate: float,
    margin_of_error: float,
    *,
    z: float = 1.96,
) -> int:
    """Calculate minimum secondary-audit sample size to bound miss-rate within +/- margin."""
    if not (0.0 < margin_of_error < 1.0):
        raise ValueError("margin_of_error must be in (0, 1)")
    p = min(max(expected_miss_rate, 0.001), 0.999)
    n = (z * z * p * (1.0 - p)) / (margin_of_error * margin_of_error)
    return int(math.ceil(n))


def compute_psi(expected: list[float], actual: list[float], *, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and current score samples."""
    if not expected or not actual:
        return 0.0
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)

    edges = np.linspace(0.0, 1.0, bins + 1)
    # Include slight margin on outer edges if scores lie outside [0, 1]
    edges[0] = min(0.0, float(min(exp_arr.min(), act_arr.min()))) - 1e-9
    edges[-1] = max(1.0, float(max(exp_arr.max(), act_arr.max()))) + 1e-9

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / max(1, len(exp_arr)), eps)
    act_pct = np.maximum(act_counts / max(1, len(act_arr)), eps)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 6)


def compute_ks_statistic(baseline: list[float], current: list[float]) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    if len(baseline) < 2 or len(current) < 2:
        return (0.0, 1.0)
    res = stats.ks_2samp(baseline, current)
    return (round(float(res.statistic), 6), round(float(res.pvalue), 6))


def compute_calibration_ece(
    y_true: list[int],
    y_prob: list[float],
    *,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability bin metrics."""
    if not y_true or len(y_true) != len(y_prob):
        return (0.0, [])
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict[str, float]] = []
    n = len(yt)
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (yp >= lo) & (yp <= hi if idx == n_bins - 1 else yp < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(yp[mask].mean())
        mean_true = float(yt[mask].mean())
        ece += (count / n) * abs(mean_true - mean_pred)
        curve.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": float(count),
                "mean_pred": round(mean_pred, 4),
                "empirical_pos_rate": round(mean_true, 4),
            }
        )
    return (round(ece, 6), curve)


def evaluate_drift(
    baseline_scores: list[float],
    current_scores: list[float],
    *,
    baseline_flag_rate: float,
    current_flag_rate: float,
    psi_warn: float = 0.15,
    psi_crit: float = 0.25,
) -> list[DriftAlert]:
    """Run PSI, KS, and flag-rate shift drift detectors and return active alerts."""
    alerts: list[DriftAlert] = []
    psi = compute_psi(baseline_scores, current_scores)
    if psi >= psi_crit:
        alerts.append(
            DriftAlert(
                metric="ml_score_psi",
                severity="critical",
                value=psi,
                threshold=psi_crit,
                message=f"Severe ML score distribution shift (PSI={psi:.3f} >= {psi_crit:.2f}).",
            )
        )
    elif psi >= psi_warn:
        alerts.append(
            DriftAlert(
                metric="ml_score_psi",
                severity="warning",
                value=psi,
                threshold=psi_warn,
                message=f"Moderate ML score distribution shift (PSI={psi:.3f} >= {psi_warn:.2f}).",
            )
        )

    ks_stat, ks_p = compute_ks_statistic(baseline_scores, current_scores)
    if len(baseline_scores) >= 20 and len(current_scores) >= 20 and ks_p < 0.01:
        alerts.append(
            DriftAlert(
                metric="ml_score_ks",
                severity="warning",
                value=ks_stat,
                threshold=0.01,
                message=f"KS two-sample test detected drift (D={ks_stat:.3f}, p={ks_p:.4f}).",
            )
        )

    rate_delta = abs(current_flag_rate - baseline_flag_rate)
    if rate_delta >= 0.10:
        alerts.append(
            DriftAlert(
                metric="flag_rate_delta",
                severity="warning",
                value=round(rate_delta, 4),
                threshold=0.10,
                message=(
                    f"Overall flag rate shifted by {rate_delta:.1%} "
                    f"(baseline={baseline_flag_rate:.1%}, current={current_flag_rate:.1%})."
                ),
            )
        )

    return alerts
