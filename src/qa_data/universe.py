"""Build a stock universe and load its price history (with caching)."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import pandas as pd

from qa_data.fetcher import fetch_daily, fetch_stock_list
from qa_data.sources import DataSource, get_source
from qa_data.sources.base import exchange_of

log = logging.getLogger(__name__)


def eligible(stock_list: pd.DataFrame) -> pd.DataFrame:
    """Shanghai/Shenzhen stocks, excluding ST and delisting names."""
    df = stock_list.copy()
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    bad_name = df["name"].astype(str).str.contains("ST|退", regex=True)
    ok_exchange = df["symbol"].map(lambda s: exchange_of(s) in ("SH", "SZ"))
    return df[~bad_name & ok_exchange].reset_index(drop=True)


def sample_symbols(stock_list: pd.DataFrame, n: int, seed: int = 42) -> list[str]:
    symbols = eligible(stock_list)["symbol"].tolist()
    if n >= len(symbols):
        return symbols
    return sorted(random.Random(seed).sample(symbols, n))


def load_prices(
    symbols: list[str],
    start: str,
    end: str | None = None,
    adjust: str = "qfq",
    source: str | DataSource = "akshare",
    data_dir: str | Path | None = None,
    refresh: bool = False,
    min_rows: int = 120,
) -> dict[str, pd.DataFrame]:
    """Fetch daily bars for each symbol; skip failures and short histories."""
    src = get_source(source) if isinstance(source, str) else source
    prices: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols, 1):
        try:
            df = fetch_daily(sym, start=start, end=end, adjust=adjust, source=src,
                             data_dir=data_dir, refresh=refresh)
        except Exception as exc:
            log.warning("skip %s: %s", sym, exc)
            continue
        if len(df) < min_rows:
            log.warning("skip %s: only %d rows", sym, len(df))
            continue
        prices[sym] = df
        log.info("[%d/%d] %s: %d rows", i, len(symbols), sym, len(df))
    return prices


def resolve_universe(
    symbols: list[str] | None,
    sample: int | None,
    seed: int,
    source: str | DataSource,
    data_dir: str | Path | None,
) -> tuple[list[str], dict[str, str]]:
    """Return (symbols, names). Names are best-effort and may be empty."""
    names: dict[str, str] = {}
    stock_list = None
    try:
        stock_list = fetch_stock_list(source=source, data_dir=data_dir)
        names = dict(zip(stock_list["symbol"].astype(str).str.zfill(6), stock_list["name"]))
    except Exception as exc:
        if not symbols:
            raise RuntimeError(f"Cannot fetch stock list to sample from: {exc}") from exc
        log.warning("stock list unavailable (%s); names will be blank", exc)
    if symbols:
        return symbols, names
    if not sample:
        raise ValueError("Provide symbols or --sample N")
    return sample_symbols(stock_list, sample, seed), names
