from __future__ import annotations

from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from .features import MODEL_FEATURES, T, TARGET


@dataclass(frozen=True)
class TrainingConfig:
    T: int = 100
    n_iter: int = 200_000
    batch_size: int = 50_000
    posterior_draws: int = 2_000
    random_seed: int = 42


def train_model(
    home: pd.DataFrame,
    away: pd.DataFrame,
    config: TrainingConfig = TrainingConfig(),
):
    """Train the odds-anchored Bayesian future-goals model used in the manuscript."""
    frames = home["relative_frame"].to_numpy(dtype="int32")
    X_home = home[MODEL_FEATURES].to_numpy(dtype="float64")
    X_away = away[MODEL_FEATURES].to_numpy(dtype="float64")
    y_home = home[TARGET].to_numpy(dtype="int32")
    y_away = away[TARGET].to_numpy(dtype="int32")

    ant_home = np.clip(
        home["ant_goals_team_odds"].to_numpy(dtype="float64"),
        0.01,
        None,
    )
    ant_away = np.clip(
        away["ant_goals_team_odds"].to_numpy(dtype="float64"),
        0.01,
        None,
    )

    beta_mu_home = np.log(ant_home / config.T)
    beta_mu_away = np.log(ant_away / config.T)

    n_obs, n_features = X_home.shape

    with pm.Model() as model:
        (
            Xh_mb,
            Xa_mb,
            yh_mb,
            ya_mb,
            frames_mb,
            beta_h_mb,
            beta_a_mb,
        ) = pm.Minibatch(
            X_home,
            X_away,
            y_home,
            y_away,
            frames,
            beta_mu_home,
            beta_mu_away,
            batch_size=config.batch_size,
        )

        remaining = (config.T - 1) - frames_mb

        sigma_alpha = np.sqrt(2.0)
        alpha = pm.GaussianRandomWalk(
            "alpha",
            sigma=sigma_alpha,
            shape=(config.T, n_features),
            init_dist=pm.Normal.dist(mu=0.0, sigma=sigma_alpha),
        )
        alpha_t = alpha[frames_mb]

        mu_beta_home = pm.Normal("mu_beta_home", mu=0.0, sigma=0.2)
        mu_beta_away = pm.Normal("mu_beta_away", mu=0.0, sigma=0.2)

        log_rate_home = (
            pm.math.sum(alpha_t * Xh_mb, axis=1)
            + mu_beta_home
            + beta_h_mb
        )
        log_rate_away = (
            pm.math.sum(alpha_t * Xa_mb, axis=1)
            + mu_beta_away
            + beta_a_mb
        )

        lambda_home = remaining * pm.math.exp(log_rate_home)
        lambda_away = remaining * pm.math.exp(log_rate_away)

        pm.Poisson(
            "y_future_home",
            mu=lambda_home,
            observed=yh_mb,
            total_size=n_obs,
        )
        pm.Poisson(
            "y_future_away",
            mu=lambda_away,
            observed=ya_mb,
            total_size=n_obs,
        )

        approx = pm.fit(
            n=config.n_iter,
            method="advi",
            random_seed=config.random_seed,
        )

    return approx


def sample_posterior(
    approx,
    draws: int = 2_000,
):
    return approx.sample(draws)


def save_posterior(inference_data, path: str) -> None:
    inference_data.to_netcdf(path)


def load_posterior(path: str):
    return az.from_netcdf(path)


def _outcome_probabilities(
    X_home: np.ndarray,
    X_away: np.ndarray,
    current_home: float,
    current_away: float,
    alpha_t: np.ndarray,
    beta_home: np.ndarray,
    beta_away: np.ndarray,
    remaining: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Posterior-predict future goals and convert final scores to W/D/L probabilities."""
    lambda_home = remaining * np.exp(alpha_t @ X_home + beta_home)
    lambda_away = remaining * np.exp(alpha_t @ X_away + beta_away)

    future_home = rng.poisson(lambda_home)
    future_away = rng.poisson(lambda_away)

    final_home = current_home + future_home
    final_away = current_away + future_away

    return (
        float(np.mean(final_home > final_away)),
        float(np.mean(final_home == final_away)),
        float(np.mean(final_home < final_away)),
        float(np.mean(lambda_home)),
        float(np.mean(lambda_away)),
    )


def predict_frames(
    home: pd.DataFrame,
    away: pd.DataFrame,
    inference_data,
    random_seed: int = 42,
    T: int = 100,
) -> pd.DataFrame:
    """Predict baseline and score/concede counterfactual outcome probabilities.

    Counterfactual deltas are defined against the preceding baseline frame, as in
    the final manuscript.
    """
    posterior = inference_data.posterior

    alpha = posterior["alpha"].values
    chains, draws, _, _ = alpha.shape
    alpha = alpha.reshape(chains * draws, T, len(MODEL_FEATURES))

    mu_beta_home = posterior["mu_beta_home"].values.reshape(-1)
    mu_beta_away = posterior["mu_beta_away"].values.reshape(-1)

    rng = np.random.default_rng(random_seed)
    records = []

    for i in range(len(home)):
        row_h = home.iloc[i]
        row_a = away.iloc[i]

        t = int(row_h["relative_frame"])
        remaining = (T - 1) - t

        Xh = row_h[MODEL_FEATURES].to_numpy(dtype=float)
        Xa = row_a[MODEL_FEATURES].to_numpy(dtype=float)

        anchor_h = np.log(max(float(row_h["ant_goals_team_odds"]), 0.01) / T)
        anchor_a = np.log(max(float(row_a["ant_goals_team_odds"]), 0.01) / T)
        beta_h = mu_beta_home + anchor_h
        beta_a = mu_beta_away + anchor_a

        current_home = float(row_h["score_team"])
        current_away = float(row_a["score_team"])
        alpha_t = alpha[:, t, :]

        p_home, p_draw, p_away, exp_h, exp_a = _outcome_probabilities(
            Xh, Xa, current_home, current_away,
            alpha_t, beta_h, beta_a, remaining, rng,
        )

        Xh_home_scores = Xh.copy()
        Xa_home_scores = Xa.copy()
        Xh_home_scores[MODEL_FEATURES.index("score_team")] += 1
        Xh_home_scores[MODEL_FEATURES.index("score_diff")] += 1
        Xa_home_scores[MODEL_FEATURES.index("score_diff")] -= 1

        p_home_hs, p_draw_hs, p_away_hs, _, _ = _outcome_probabilities(
            Xh_home_scores,
            Xa_home_scores,
            current_home + 1,
            current_away,
            alpha_t,
            beta_h,
            beta_a,
            remaining,
            rng,
        )

        Xh_away_scores = Xh.copy()
        Xa_away_scores = Xa.copy()
        Xa_away_scores[MODEL_FEATURES.index("score_team")] += 1
        Xa_away_scores[MODEL_FEATURES.index("score_diff")] += 1
        Xh_away_scores[MODEL_FEATURES.index("score_diff")] -= 1

        p_home_as, p_draw_as, p_away_as, _, _ = _outcome_probabilities(
            Xh_away_scores,
            Xa_away_scores,
            current_home,
            current_away + 1,
            alpha_t,
            beta_h,
            beta_a,
            remaining,
            rng,
        )

        records.append(
            {
                "game_id": int(row_h["game_id"]),
                "relative_frame": t,
                "ant_future_goals_home": exp_h,
                "ant_future_goals_away": exp_a,
                "p_home_win": p_home,
                "p_draw": p_draw,
                "p_away_win": p_away,
                "p_home_win_if_home_scores": p_home_hs,
                "p_draw_if_home_scores": p_draw_hs,
                "p_away_win_if_home_scores": p_away_hs,
                "p_home_win_if_away_scores": p_home_as,
                "p_draw_if_away_scores": p_draw_as,
                "p_away_win_if_away_scores": p_away_as,
            }
        )

    return add_counterfactual_deltas(pd.DataFrame(records))


def add_counterfactual_deltas(frames: pd.DataFrame) -> pd.DataFrame:
    """Compute Eq. (5)/(6)-style deltas against the previous baseline frame.

    Win-score deltas that are negative and win-concede deltas that are positive
    are clipped to zero for physical consistency, matching the final analysis.
    """
    df = frames.copy()

    baseline_cols = ["p_home_win", "p_draw", "p_away_win"]
    home_cf = [
        "p_home_win_if_home_scores",
        "p_draw_if_home_scores",
        "p_away_win_if_home_scores",
    ]
    away_cf = [
        "p_home_win_if_away_scores",
        "p_draw_if_away_scores",
        "p_away_win_if_away_scores",
    ]

    for col in baseline_cols:
        df[f"d_{col}"] = (
            df.groupby("game_id")[col]
            .diff()
            .fillna(0.0)
        )

    for cf_cols in (home_cf, away_cf):
        for cf_col, base_col in zip(cf_cols, baseline_cols):
            previous = (
                df.groupby("game_id")[base_col]
                .shift(1)
                .fillna(df[base_col])
            )
            df[f"d_{cf_col}"] = df[cf_col] - previous

    # Preserve raw values for diagnostics.
    for column in [
        "d_p_home_win_if_home_scores",
        "d_p_home_win_if_away_scores",
        "d_p_away_win_if_away_scores",
        "d_p_away_win_if_home_scores",
    ]:
        df[f"{column}_raw"] = df[column]

    df["d_p_home_win_if_home_scores"] = (
        df["d_p_home_win_if_home_scores"].clip(lower=0.0)
    )
    df["d_p_home_win_if_away_scores"] = (
        df["d_p_home_win_if_away_scores"].clip(upper=0.0)
    )
    df["d_p_away_win_if_away_scores"] = (
        df["d_p_away_win_if_away_scores"].clip(lower=0.0)
    )
    df["d_p_away_win_if_home_scores"] = (
        df["d_p_away_win_if_home_scores"].clip(upper=0.0)
    )
    return df
