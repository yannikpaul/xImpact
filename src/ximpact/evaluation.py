from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Multiclass ECE based on confidence and correctness."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == y_true

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if not mask.any():
            continue
        ece += (
            mask.mean()
            * abs(correct[mask].mean() - confidence[mask].mean())
        )
    return float(ece)


def ranked_probability_score(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Mean Ranked Probability Score for ordered away/draw/home outcomes."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    observed = np.zeros_like(probabilities)
    observed[np.arange(len(y_true)), y_true] = 1.0

    cumulative_p = np.cumsum(probabilities, axis=1)[:, :-1]
    cumulative_o = np.cumsum(observed, axis=1)[:, :-1]
    return float(np.mean(np.sum((cumulative_p - cumulative_o) ** 2, axis=1)))


def rank_agreement(
    player_values: pd.DataFrame,
    vaep_col: str = "vaep_adjusted",
    ximpact_col: str = "xImpact_points",
) -> dict[str, float]:
    tau, tau_p = kendalltau(
        player_values[vaep_col],
        player_values[ximpact_col],
    )
    rho, rho_p = spearmanr(
        player_values[vaep_col],
        player_values[ximpact_col],
    )
    return {
        "kendall_tau": float(tau),
        "kendall_p": float(tau_p),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
    }


def correlation_with_points(
    team_values: pd.DataFrame,
    metric_col: str,
    points_col: str = "actual_points",
) -> dict[str, float]:
    r, p = pearsonr(team_values[metric_col], team_values[points_col])
    rho, p_rho = spearmanr(team_values[metric_col], team_values[points_col])
    return {
        "pearson_r": float(r),
        "pearson_p": float(p),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
    }
