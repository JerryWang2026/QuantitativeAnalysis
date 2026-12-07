from __future__ import annotations

import os

import pandas as pd

from qa_data.sources.base import (
    Adjust,
    exchange_of,
    finalize_daily,
    normalize_symbol,
    to_yyyymmdd,
    validate_adjust,
)

TOKEN_ENV = "TUSHARE_TOKEN"


def to_ts_code(symbol: str) -> str:
    return f"{normalize_symbol(symbol)}.{exchange_of(symbol)}"


class TushareSource:
    """Tushare Pro source; requires a token in ``TUSHARE_TOKEN``."""

    name = "tushare"

    def __init__(self, token: str | None = None, client=None):
        if client is None:
            try:
                import tushare as client  # noqa: PLC0415
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Install with: pip install 'qa-data[tushare]'") from exc
        token = token or os.environ.get(TOKEN_ENV)
        if not token:
            raise RuntimeError(f"Tushare token missing; set the {TOKEN_ENV} environment variable")
        self._ts = client
        self._token = token
        self._pro = client.pro_api(token)

    def stock_list(self) -> pd.DataFrame:
        df = self._pro.stock_basic(exchange="", list_status="L", fields="symbol,name")
        return df[["symbol", "name"]].reset_index(drop=True)

    def daily(self, symbol: str, start: str, end: str, adjust: Adjust = "qfq") -> pd.DataFrame:
        adjust = validate_adjust(adjust)
        df = self._ts.pro_bar(
            ts_code=to_ts_code(symbol),
            api=self._pro,
            adj=None if adjust == "none" else adjust,
            start_date=to_yyyymmdd(start),
            end_date=to_yyyymmdd(end),
        )
        if df is None or df.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])
        df = df.rename(columns={"trade_date": "date", "vol": "volume"})
        # Tushare: volume in lots (100 shares), amount in thousand CNY.
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000
        return finalize_daily(df)
