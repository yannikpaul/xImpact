from __future__ import annotations

import argparse

import pandas as pd

from ximpact.metric import compute_action_values
from ximpact.paths import ProjectPaths


def main(root: str, adjusted_actions_h5: str) -> None:
    paths = ProjectPaths.from_root(root)
    paths.ensure()

    actions = pd.read_hdf(adjusted_actions_h5, key="data")
    probabilities = pd.read_hdf(paths.win_probabilities, key="data")

    ximpact = compute_action_values(actions, probabilities)
    ximpact.to_hdf(
        paths.ximpact_actions,
        key="data",
        mode="w",
        format="table",
    )
    print(paths.ximpact_actions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--adjusted-actions-h5",
        required=True,
        help="Action-level output from the risk-adjusted VAEP stage.",
    )
    args = parser.parse_args()
    main(args.root, args.adjusted_actions_h5)
