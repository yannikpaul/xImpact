from __future__ import annotations

import numpy as np
import pandas as pd


def ximpact_components(
    delta_scores_adjusted,
    delta_concedes_adjusted,
    delta_outcome_if_scores,
    delta_outcome_if_concedes,
):
    """Equations (7) and (8): action-level scoring/conceding impact."""
    score_component = (
        np.asarray(delta_scores_adjusted, dtype=float)
        * np.asarray(delta_outcome_if_scores, dtype=float)
    )
    concede_component = (
        np.asarray(delta_concedes_adjusted, dtype=float)
        * np.asarray(delta_outcome_if_concedes, dtype=float)
    )
    return score_component, concede_component


def ximpact_outcome(
    delta_scores_adjusted,
    delta_concedes_adjusted,
    delta_outcome_if_scores,
    delta_outcome_if_concedes,
):
    """Equations (9)/(10): expected change in one outcome probability."""
    score_component, concede_component = ximpact_components(
        delta_scores_adjusted,
        delta_concedes_adjusted,
        delta_outcome_if_scores,
        delta_outcome_if_concedes,
    )
    return score_component - concede_component


def ximpact_points(ximpact_win, ximpact_draw):
    """Equation (11): translate win/draw impact into expected league points."""
    return 3.0 * np.asarray(ximpact_win, dtype=float) + np.asarray(
        ximpact_draw,
        dtype=float,
    )


def compute_action_values(
    actions: pd.DataFrame,
    frame_probabilities: pd.DataFrame,
) -> pd.DataFrame:
    """Attach match-level leverage and compute xImpact_win/draw/points.

    Required action columns:
      game_id, relative_frame, team_id, home_team_id,
      offensive_value, defensive_value

    Here offensive_value and defensive_value are the risk-adjusted VAEP
    delta components from Stage 1 of the framework.
    """
    df = actions.merge(
        frame_probabilities,
        on=["game_id", "relative_frame"],
        how="left",
        validate="many_to_one",
    )

    is_home = df["team_id"].eq(df["home_team_id"])

    df["d_p_win_if_scores"] = np.where(
        is_home,
        df["d_p_home_win_if_home_scores"],
        df["d_p_away_win_if_away_scores"],
    )
    df["d_p_win_if_concedes"] = np.where(
        is_home,
        df["d_p_home_win_if_away_scores"],
        df["d_p_away_win_if_home_scores"],
    )
    df["d_p_draw_if_scores"] = np.where(
        is_home,
        df["d_p_draw_if_home_scores"],
        df["d_p_draw_if_away_scores"],
    )
    df["d_p_draw_if_concedes"] = np.where(
        is_home,
        df["d_p_draw_if_away_scores"],
        df["d_p_draw_if_home_scores"],
    )

    df["xImpact_win_scores"] = (
        df["offensive_value"] * df["d_p_win_if_scores"]
    )
    df["xImpact_win_concedes"] = (
        df["defensive_value"] * df["d_p_win_if_concedes"]
    )
    df["xImpact_draw_scores"] = (
        df["offensive_value"] * df["d_p_draw_if_scores"]
    )
    df["xImpact_draw_concedes"] = (
        df["defensive_value"] * df["d_p_draw_if_concedes"]
    )

    df["xImpact_win"] = (
        df["xImpact_win_scores"] - df["xImpact_win_concedes"]
    )
    df["xImpact_draw"] = (
        df["xImpact_draw_scores"] - df["xImpact_draw_concedes"]
    )
    df["xImpact_points"] = ximpact_points(
        df["xImpact_win"],
        df["xImpact_draw"],
    )
    return df
