from __future__ import annotations

import argparse


PUBLISHED_REFERENCE = {
    "win_probability_ece_overall": 0.022,
    "win_probability_ece_final_10_percent": 0.010,
    "anticipated_goals_mae_home": 0.13,
    "anticipated_goals_mae_away": 0.10,
    "anticipated_goals_r_home": 0.95,
    "anticipated_goals_r_away": 0.95,
    "winner_identification_ximpact_points": 0.937,
    "winner_identification_vaep_adjusted": 0.857,
    "player_kendall_tau": 0.72,
    "player_spearman_rho": 0.89,
    "players_changing_quartile": 0.329,
    "mean_absolute_rank_shift": 58.9,
}


def main() -> None:
    print("Reference values reported in the final manuscript")
    print("------------------------------------------------")
    for key, value in PUBLISHED_REFERENCE.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    main()
