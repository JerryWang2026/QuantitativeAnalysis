from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from qa_data import storage
from qa_data.sources import DataSource, get_source
from qa_data.sources.base import normalize_symbol, to_yyyymmdd, validate_adjust


def _resolve(source: str | DataSource) -> DataSource:
    return get_source(source) if isinstance(source, str) else source


def daily_path(
    symbol: str, start: str, end: str, adjust: str, source_name: str, fmt: str, base: Path
) -> Path:
    name = f"{normalize_symbol(symbol)}_{to_yyyymmdd(start)}_{to_yyyymmdd(end)}_{adjust}.{fmt}"
    return base / source_name / "daily" / name


def fetch_daily(
    symbol: str,
    start: str = "2015-01-01",
    end: str | None = None,
    adjust: str = "qfq",
    source: str | DataSource = "akshare",
    fmt: str = "parquet",
    data_dir: str | Path | None = None,
    refresh: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars, reusing a cached file unless ``refresh`` is set."""
    adjust = validate_adjust(adjust)
    if fmt not in storage.FORMATS:
        raise ValueError(f"fmt must be one of {storage.FORMATS}")
    end = end or date.today().isoformat()
    src = _resolve(source)
    path = daily_path(symbol, start, end, adjust, src.name, fmt, storage.data_dir(data_dir))
    if save and not refresh and path.exists():
        return storage.load(path)
    df = src.daily(symbol, start, end, adjust)
    if save:
        storage.save(df, path)
    return df


def fetch_stock_list(
    source: str | DataSource = "akshare",
    fmt: str = "csv",
    data_dir: str | Path | None = None,
    refresh: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    src = _resolve(source)
    path = storage.data_dir(data_dir) / src.name / f"stock_list.{fmt}"
    if save and not refresh and path.exists():
        return storage.load(path)
    df = src.stock_list()
    if save:
        storage.save(df, path)
    return df
