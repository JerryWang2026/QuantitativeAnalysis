from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Protocol

import pandas as pd

Adjust = Literal["qfq", "hfq", "none"]
ADJUST_CHOICES: tuple[str, ...] = ("qfq", "hfq", "none")

DAILY_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]
STOCK_LIST_COLUMNS = ["symbol", "name"]


class DataSource(Protocol):
    name: str

    def stock_list(self) -> pd.DataFrame:
        """Return all A-share stocks with columns ``symbol`` and ``name``."""

    def daily(self, symbol: str, start: str, end: str, adjust: Adjust = "qfq") -> pd.DataFrame:
        """Return daily bars with :data:`DAILY_COLUMNS` (volume in shares, amount in CNY)."""


def normalize_symbol(symbol: str) -> str:
    """Accept ``000001``, ``sz000001``, ``000001.SZ`` etc. and return the 6-digit code."""
    s = symbol.strip().upper()
    for prefix in ("SH", "SZ", "BJ"):
        if s.startswith(prefix):
            s = s[2:]
        if s.endswith("." + prefix):
            s = s[: -3]
    if not (len(s) == 6 and s.isdigit()):
        raise ValueError(f"Invalid A-share symbol: {symbol!r}")
    return s


def exchange_of(symbol: str) -> str:
    """Return ``SH``, ``SZ`` or ``BJ`` for a 6-digit A-share code."""
    code = normalize_symbol(symbol)
    if code.startswith(("4", "8", "92")):
        return "BJ"
    if code.startswith(("6", "9")):
        return "SH"
    return "SZ"


def to_yyyymmdd(value: str | date | datetime) -> str:
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y%m%d")
    return pd.Timestamp(value).strftime("%Y%m%d")


def validate_adjust(adjust: str) -> Adjust:
    if adjust not in ADJUST_CHOICES:
        raise ValueError(f"adjust must be one of {ADJUST_CHOICES}, got {adjust!r}")
    return adjust  # type: ignore[return-value]


def finalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    out = df[DAILY_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"])
    for col in DAILY_COLUMNS[1:]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.sort_values("date").reset_index(drop=True)
