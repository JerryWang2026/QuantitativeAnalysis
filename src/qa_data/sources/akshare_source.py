from __future__ import annotations

import logging

import pandas as pd

from qa_data.sources.base import (
    Adjust,
    exchange_of,
    finalize_daily,
    normalize_symbol,
    to_yyyymmdd,
    validate_adjust,
)

log = logging.getLogger(__name__)

_EM_RENAME = {
    "日期": "date",
    "开盘": "open",
    "最高": "high",
    "最低": "low",
    "收盘": "close",
    "成交量": "volume",
    "成交额": "amount",
}


class AkShareSource:
    """Free data via AkShare: East Money first, Sina as fallback (e.g. when rate-limited)."""

    name = "akshare"

    def __init__(self, client=None):
        if client is None:
            import akshare as client  # noqa: PLC0415
        self._ak = client
        self._em_failed = False

    def _func(self, *names: str):
        # AkShare renames functions between versions (e.g. stock_zh_a_hist -> stock_zh_a_hist_em).
        for name in names:
            try:
                return getattr(self._ak, name)
            except AttributeError:
                continue
        raise AttributeError(f"AkShare has none of: {', '.join(names)}")

    def stock_list(self) -> pd.DataFrame:
        df = self._ak.stock_info_a_code_name()
        df = df.rename(columns={"code": "symbol"})[["symbol", "name"]]
        df["symbol"] = df["symbol"].astype(str).str.zfill(6)
        return df.reset_index(drop=True)

    def daily(self, symbol: str, start: str, end: str, adjust: Adjust = "qfq") -> pd.DataFrame:
        adjust = validate_adjust(adjust)
        code = normalize_symbol(symbol)
        args = (to_yyyymmdd(start), to_yyyymmdd(end), "" if adjust == "none" else adjust)
        if not self._em_failed:
            try:
                return self._daily_em(code, *args)
            except Exception as exc:
                # Retrying East Money while rate-limited prolongs the ban, so stick with Sina.
                self._em_failed = True
                log.warning("East Money fetch failed (%s); using Sina for this session", exc)
        return self._daily_sina(code, *args)

    def _daily_em(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
        fn = self._func("stock_zh_a_hist_em", "stock_zh_a_hist")
        df = fn(symbol=code, period="daily", start_date=start, end_date=end, adjust=adjust)
        df = df.rename(columns=_EM_RENAME)
        # East Money reports volume in lots (手, 100 shares).
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100
        return finalize_daily(df)

    def _daily_sina(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
        fn = self._func("stock_zh_a_hist_sina", "stock_zh_a_daily")
        sina_symbol = exchange_of(code).lower() + code
        df = fn(symbol=sina_symbol, start_date=start, end_date=end, adjust=adjust)
        return finalize_daily(df)  # Sina volume is already in shares
