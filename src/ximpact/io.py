from __future__ import annotations

from pathlib import Path

import pandas as pd


def store_frames(frame: pd.DataFrame, path: str | Path, key: str = "data") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_hdf(path, key=key, mode="w", format="table")


def load_frames(path: str | Path, key: str = "data") -> pd.DataFrame:
    return pd.read_hdf(path, key=key)
