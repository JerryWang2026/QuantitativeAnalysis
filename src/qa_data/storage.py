from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import pandas as pd

Format = Literal["csv", "parquet"]
FORMATS: tuple[str, ...] = ("csv", "parquet")
DATA_DIR_ENV = "QA_DATA_DIR"


def data_dir(base: str | Path | None = None) -> Path:
    return Path(base or os.environ.get(DATA_DIR_ENV, "data"))


def save(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return path


def load(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path, dtype={"symbol": str})
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df
    raise ValueError(f"Unsupported file type: {path.suffix}")
