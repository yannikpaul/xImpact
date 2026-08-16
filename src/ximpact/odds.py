from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import shin
from scipy.stats import poisson


def _build_poisson_lookup(
    lambda_max: float = 5.0,
    step: float = 0.02,
) -> pd.DataFrame:
    values = np.arange(step, lambda_max + step, step)
    records = []
    max_goals = 12

    for home_rate in values:
        home_pmf = poisson.pmf(np.arange(max_goals + 1), home_rate)
        for away_rate in values:
            away_pmf = poisson.pmf(np.arange(max_goals + 1), away_rate)
            matrix = np.outer(home_pmf, away_pmf)
            p_home = np.tril(matrix, -1).sum()
            p_draw = np.trace(matrix)
            p_away = np.triu(matrix, 1).sum()

            total_rate = home_rate + away_rate
            p_under_25 = poisson.cdf(2, total_rate)
            p_over_25 = 1.0 - p_under_25

            records.append(
                (
                    home_rate,
                    away_rate,
                    p_home,
                    p_draw,
                    p_away,
                    p_over_25,
                    p_under_25,
                )
            )

    return pd.DataFrame(
        records,
        columns=[
            "lambda_home",
            "lambda_away",
            "p_home",
            "p_draw",
            "p_away",
            "p_over25",
            "p_under25",
        ],
    )


def inverted_poisson(
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over25: float | None = None,
    p_under25: float | None = None,
    lookup: pd.DataFrame | None = None,
) -> tuple[float, float]:
    """Infer anticipated home/away goals from market-implied probabilities."""
    if lookup is None:
        lookup = _build_poisson_lookup()

    error = (
        (lookup["p_home"] - p_home) ** 2
        + (lookup["p_draw"] - p_draw) ** 2
        + (lookup["p_away"] - p_away) ** 2
    )

    if p_over25 is not None and p_under25 is not None:
        error = (
            error
            + (lookup["p_over25"] - p_over25) ** 2
            + (lookup["p_under25"] - p_under25) ** 2
        )

    row = lookup.loc[error.idxmin()]
    return float(row["lambda_home"]), float(row["lambda_away"])


def preprocess_odds(files: list[str | Path]) -> pd.DataFrame:
    """Preprocess the league betting-odds files used by the research workflow.

    Expected legacy columns include:
    HomeTeam, AwayTeam, BbAvH, BbAvD, BbAvA, BbAv>2.5, BbAv<2.5.
    """
    lookup = _build_poisson_lookup()
    frames: list[pd.DataFrame] = []

    for file in files:
        df = pd.read_csv(file).copy()

        probabilities = [
            shin.calculate_implied_probabilities([h, d, a], full_output=False)
            for h, d, a in df[["BbAvH", "BbAvD", "BbAvA"]].itertuples(index=False)
        ]
        df[["pH", "pD", "pA"]] = pd.DataFrame(probabilities, index=df.index)

        df["prior_home_vs_draw"] = np.log(df["pH"] / df["pD"])
        df["prior_away_vs_draw"] = np.log(df["pA"] / df["pD"])
        df["prior_draw_logit"] = np.log(df["pD"] / (1.0 - df["pD"]))

        home_two_way = df["pH"] / (df["pH"] + df["pA"])
        df["prior_home_away"] = np.log(home_two_way / (1.0 - home_two_way))

        has_ou = df["BbAv>2.5"].notna() & df["BbAv<2.5"].notna()
        raw_over = 1.0 / df["BbAv>2.5"]
        raw_under = 1.0 / df["BbAv<2.5"]
        total = raw_over + raw_under
        df["pOver25"] = np.where(has_ou, raw_over / total, np.nan)
        df["pUnder25"] = np.where(has_ou, raw_under / total, np.nan)

        expected = []
        for row in df[["pH", "pD", "pA", "pOver25", "pUnder25"]].itertuples(index=False):
            p_h, p_d, p_a, p_o, p_u = row
            if pd.isna(p_o):
                expected.append(inverted_poisson(p_h, p_d, p_a, lookup=lookup))
            else:
                expected.append(
                    inverted_poisson(p_h, p_d, p_a, p_o, p_u, lookup=lookup)
                )

        df[["ant_goals_home_odds", "ant_goals_away_odds"]] = pd.DataFrame(
            expected,
            index=df.index,
        )
        frames.append(df)

    return pd.concat(frames, ignore_index=True)
