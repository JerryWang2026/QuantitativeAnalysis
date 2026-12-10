"""Fuzzy stock lookup by code, (partial) Chinese name or pinyin.

Examples that all resolve to 600519 贵州茅台: ``600519``, ``sh600519``, ``贵州茅台``, ``茅台``,
``gzmt`` (pinyin initials) and ``maotai`` (full pinyin).
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

from qa_data.fetcher import fetch_daily, fetch_stock_list
from qa_data.indicators import macd, rsi, sma
from qa_data.sources import DataSource
from qa_data.sources.base import normalize_symbol

SEARCH_COLUMNS = ["symbol", "name", "score", "match"]

# Scores: higher = better. Anything >= EXACT counts as a definitive hit.
EXACT = 90
STRONG = 60
_TIERS = {
    "code": 100, "name": 95, "initials": 92, "pinyin": 91,
    "code_prefix": 80, "name_prefix": 75, "initials_prefix": 70, "pinyin_prefix": 68,
    "name_contains": 60, "pinyin_contains": 50, "initials_contains": 45, "name_chars": 30,
}

_BRACKETS = re.compile(r"[(（\[【].*?[)）\]】]")
_ST = re.compile(r"^\*?ST")


class AmbiguousSymbol(ValueError):
    """Raised when a query matches several stocks; ``candidates`` holds them."""

    def __init__(self, query: str, candidates: pd.DataFrame):
        self.query = query
        self.candidates = candidates
        listing = "、".join(f"{s} {n}" for s, n in zip(candidates["symbol"], candidates["name"]))
        super().__init__(f"{query!r} matches several stocks: {listing}")


class SymbolNotFound(ValueError):
    pass


def normalize_text(text: str) -> str:
    """Full-width -> half-width, drop spaces/brackets, upper-case."""
    s = unicodedata.normalize("NFKC", str(text))
    s = _BRACKETS.sub("", s)
    return re.sub(r"\s+", "", s).upper()


def _pinyin(name: str) -> tuple[str, str]:
    """Return (full pinyin, initials), upper-case; '' if pypinyin is unavailable."""
    try:
        from pypinyin import Style, lazy_pinyin  # noqa: PLC0415
    except ImportError:  # pragma: no cover - optional
        return "", ""
    full = lazy_pinyin(name, errors=lambda s: list(s))
    initials = lazy_pinyin(name, style=Style.FIRST_LETTER, errors=lambda s: list(s))
    return "".join(full).upper(), "".join(initials).upper()


@lru_cache(maxsize=8)
def _index(pairs: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    rows = []
    for sym, name in pairs:
        key = normalize_text(name)
        core = _ST.sub("", key)
        full, initials = _pinyin(core)
        rows.append((sym, name, key, core, full, initials))
    return pd.DataFrame(rows, columns=["symbol", "name", "key", "core", "pinyin", "initials"])


def build_index(stocks: pd.DataFrame) -> pd.DataFrame:
    syms = stocks["symbol"].astype(str).str.zfill(6)
    return _index(tuple(zip(syms, stocks["name"].astype(str))))


def _is_subsequence(needle: str, hay: str) -> bool:
    it = iter(hay)
    return all(ch in it for ch in needle)


def _score(q: str, row) -> tuple[int, str]:
    sym, key, core, full, ini = row.symbol, row.key, row.core, row.pinyin, row.initials
    if q.isdigit():
        if q == sym:
            return _TIERS["code"], "code"
        if sym.startswith(q):
            return _TIERS["code_prefix"], "code_prefix"
        return 0, ""
    if q in (key, core):
        return _TIERS["name"], "name"
    if q.isascii() and q.isalpha():
        if q == ini:
            return _TIERS["initials"], "initials"
        if q == full:
            return _TIERS["pinyin"], "pinyin"
        if ini.startswith(q):
            return _TIERS["initials_prefix"], "initials_prefix"
        if full.startswith(q):
            return _TIERS["pinyin_prefix"], "pinyin_prefix"
    if key.startswith(q) or core.startswith(q):
        return _TIERS["name_prefix"], "name_prefix"
    if q in key:
        return _TIERS["name_contains"], "name_contains"
    if q.isascii() and q.isalpha():
        if len(q) >= 3 and q in full:
            return _TIERS["pinyin_contains"], "pinyin_contains"
        if len(q) >= 2 and q in ini:
            return _TIERS["initials_contains"], "initials_contains"
        return 0, ""
    if len(q) >= 2 and _is_subsequence(q, key):
        return _TIERS["name_chars"], "name_chars"
    return 0, ""


def search_stocks(query: str, stocks: pd.DataFrame, limit: int | None = 10) -> pd.DataFrame:
    """Rank stocks matching ``query``; returns columns :data:`SEARCH_COLUMNS`."""
    q = normalize_text(query)
    if not q:
        return pd.DataFrame(columns=SEARCH_COLUMNS)
    try:  # sh600519 / 600519.SH -> 600519
        q = normalize_symbol(q)
    except ValueError:
        pass
    idx = build_index(stocks)
    scored = [(r.symbol, r.name, *_score(q, r)) for r in idx.itertuples(index=False)]
    out = pd.DataFrame(scored, columns=SEARCH_COLUMNS)
    out = out[out["score"] > 0]
    # Tie-break: shorter names first (closer match), then code.
    out = out.assign(_len=out["name"].str.len()).sort_values(
        ["score", "_len", "symbol"], ascending=[False, True, True]).drop(columns="_len")
    out = out.reset_index(drop=True)
    return out.head(limit) if limit else out


def pick_unique(candidates: pd.DataFrame) -> str | None:
    """Return the symbol if the ranked candidates contain one clear winner."""
    if candidates.empty:
        return None
    if len(candidates) == 1:
        return candidates.at[0, "symbol"]
    top, second = candidates.at[0, "score"], candidates.at[1, "score"]
    if top >= EXACT and top > second:
        return candidates.at[0, "symbol"]
    # A single strong (prefix / substring) hit beats loose character-order matches.
    if top >= STRONG and second < STRONG:
        return candidates.at[0, "symbol"]
    return None


def resolve_symbol(query: str, stocks: pd.DataFrame | None = None, limit: int = 10) -> str:
    """Return the 6-digit code for a code/name/pinyin query.

    Raises :class:`AmbiguousSymbol` (with ``.candidates``) or :class:`SymbolNotFound`.
    A plain 6-digit code is accepted without needing the stock list.
    """
    try:
        return normalize_symbol(query)
    except ValueError:
        pass
    if stocks is None:
        raise SymbolNotFound(f"No stock list available to look up {query!r}")
    cands = search_stocks(query, stocks, limit=limit)
    sym = pick_unique(cands)
    if sym:
        return sym
    if cands.empty:
        raise SymbolNotFound(f"No stock matches {query!r}")
    raise AmbiguousSymbol(query, cands)


def resolve_symbols(
    queries: list[str],
    source: str | DataSource = "akshare",
    data_dir: str | Path | None = None,
) -> list[str]:
    """Resolve each query; only loads the (cached) stock list if a non-code is given."""
    stocks = None
    out = []
    for q in queries:
        try:
            code = normalize_symbol(q)
        except ValueError:
            if stocks is None:
                stocks = fetch_stock_list(source=source, data_dir=data_dir)
            code = resolve_symbol(q, stocks)
        if code not in out:
            out.append(code)
    return out


def snapshot(df: pd.DataFrame) -> dict:
    """Latest quote and key indicators from daily bars (needs ~60+ rows for all fields)."""
    df = df.sort_values("date").reset_index(drop=True)
    close = df["close"].astype(float)
    last = df.iloc[-1]
    m = macd(close)

    def pct(n: int) -> float:
        return float(close.iloc[-1] / close.iloc[-1 - n] - 1) if len(close) > n else float("nan")

    info = {
        "date": str(pd.to_datetime(last["date"]).date()),
        "open": float(last["open"]), "high": float(last["high"]),
        "low": float(last["low"]), "close": float(last["close"]),
        "volume": float(last["volume"]),
        "change_pct": pct(1), "ret_5d": pct(5), "ret_20d": pct(20), "ret_60d": pct(60),
        "high_52w": float(close.tail(250).max()), "low_52w": float(close.tail(250).min()),
        "rsi6": float(rsi(close, 6).iloc[-1]), "rsi14": float(rsi(close, 14).iloc[-1]),
        "dif": float(m["dif"].iloc[-1]), "dea": float(m["dea"].iloc[-1]),
        "macd_hist": float(m["hist"].iloc[-1]),
    }
    for w in (5, 20, 60):
        info[f"ma{w}"] = float(sma(close, w).iloc[-1])
    return info


def lookup(
    query: str,
    source: str | DataSource = "akshare",
    days: int = 400,
    adjust: str = "qfq",
    data_dir: str | Path | None = None,
    limit: int = 10,
) -> dict:
    """Search and, if there is one clear match, load its recent bars.

    Returns ``{"candidates": DataFrame, "symbol": str|None, "name": str, "bars": DataFrame|None,
    "snapshot": dict|None}``.
    """
    stocks = fetch_stock_list(source=source, data_dir=data_dir)
    cands = search_stocks(query, stocks, limit=limit)
    sym = pick_unique(cands)
    result = {"candidates": cands, "symbol": sym, "name": "", "bars": None, "snapshot": None}
    if sym is None:
        return result
    result["name"] = cands.loc[cands["symbol"] == sym, "name"].iloc[0]
    start = (date.today() - timedelta(days=days)).isoformat()
    bars = fetch_daily(sym, start=start, adjust=adjust, source=source, data_dir=data_dir)
    result["bars"] = bars
    if not bars.empty:
        result["snapshot"] = snapshot(bars)
    return result
