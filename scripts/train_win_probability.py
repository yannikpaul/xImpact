from __future__ import annotations

import argparse

import pandas as pd

from ximpact.paths import ProjectPaths
from ximpact.win_probability import (
    TrainingConfig,
    sample_posterior,
    save_posterior,
    train_model,
)


def main(root: str, home_h5: str, away_h5: str) -> None:
    paths = ProjectPaths.from_root(root)
    paths.ensure()

    home = pd.read_hdf(home_h5, key="data")
    away = pd.read_hdf(away_h5, key="data")

    config = TrainingConfig(
        T=100,
        n_iter=200_000,
        batch_size=50_000,
        posterior_draws=2_000,
        random_seed=42,
    )
    approximation = train_model(home, away, config)
    posterior = sample_posterior(
        approximation,
        draws=config.posterior_draws,
    )
    save_posterior(posterior, str(paths.win_probability_model))
    print(paths.win_probability_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--home-h5", required=True)
    parser.add_argument("--away-h5", required=True)
    args = parser.parse_args()
    main(args.root, args.home_h5, args.away_h5)
