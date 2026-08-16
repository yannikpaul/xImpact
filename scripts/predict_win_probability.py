from __future__ import annotations

import argparse

import pandas as pd

from ximpact.paths import ProjectPaths
from ximpact.win_probability import load_posterior, predict_frames


def main(root: str, home_h5: str, away_h5: str) -> None:
    paths = ProjectPaths.from_root(root)
    paths.ensure()

    home = pd.read_hdf(home_h5, key="data")
    away = pd.read_hdf(away_h5, key="data")
    posterior = load_posterior(str(paths.win_probability_model))

    predictions = predict_frames(
        home,
        away,
        posterior,
        random_seed=42,
        T=100,
    )
    predictions.to_hdf(
        paths.win_probabilities,
        key="data",
        mode="w",
        format="table",
    )
    print(paths.win_probabilities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--home-h5", required=True)
    parser.add_argument("--away-h5", required=True)
    args = parser.parse_args()
    main(args.root, args.home_h5, args.away_h5)
