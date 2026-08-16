import pandas as pd

from ximpact.win_probability import add_counterfactual_deltas


def test_counterfactuals_use_previous_baseline():
    frames = pd.DataFrame(
        {
            "game_id": [1, 1],
            "relative_frame": [0, 1],
            "p_home_win": [0.40, 0.42],
            "p_draw": [0.30, 0.29],
            "p_away_win": [0.30, 0.29],
            "p_home_win_if_home_scores": [0.60, 0.65],
            "p_draw_if_home_scores": [0.23, 0.20],
            "p_away_win_if_home_scores": [0.17, 0.15],
            "p_home_win_if_away_scores": [0.20, 0.18],
            "p_draw_if_away_scores": [0.28, 0.25],
            "p_away_win_if_away_scores": [0.52, 0.57],
        }
    )

    result = add_counterfactual_deltas(frames)

    # At t=1, the home-score counterfactual is compared with baseline t=0.
    assert abs(result.loc[1, "d_p_home_win_if_home_scores"] - 0.25) < 1e-12

    # At t=1, conceding lowers home win probability relative to t=0.
    assert abs(result.loc[1, "d_p_home_win_if_away_scores"] + 0.22) < 1e-12
