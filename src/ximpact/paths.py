from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @classmethod
    def from_root(cls, root: str | Path = ".") -> "ProjectPaths":
        return cls(Path(root).resolve())

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def odds_dir(self) -> Path:
        return self.data_dir / "odds"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def context_train(self) -> Path:
        return self.data_dir / "context_train.h5"

    @property
    def context_test(self) -> Path:
        return self.data_dir / "context_test.h5"

    @property
    def win_probability_model(self) -> Path:
        return self.models_dir / "win_probability_posterior.nc"

    @property
    def win_probabilities(self) -> Path:
        return self.results_dir / "win_probabilities.h5"

    @property
    def ximpact_actions(self) -> Path:
        return self.results_dir / "ximpact_actions.h5"

    @property
    def evaluation(self) -> Path:
        return self.results_dir / "evaluation.json"

    def ensure(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.odds_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
