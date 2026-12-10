"""Offline synthetic data for trying the tools without network access."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from qa_data.sources.base import Adjust, finalize_daily, normalize_symbol

_NAMES = {
    "600519": "贵州茅台", "000001": "平安银行", "300750": "宁德时代", "601318": "中国平安",
    "000858": "五粮液", "600036": "招商银行", "002594": "比亚迪", "600900": "长江电力",
}


class DemoSource:
    """Deterministic random-walk prices per symbol (not real market data)."""

    name = "demo"

    def stock_list(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": list(_NAMES), "name": [f"{n}(示例)" for n in _NAMES.values()]})

    def daily(self, symbol: str, start: str, end: str, adjust: Adjust = "qfq") -> pd.DataFrame:
        code = normalize_symbol(symbol)
        dates = pd.bdate_range("2010-01-01", end)
        rng = np.random.default_rng(zlib.crc32(code.encode()))
        n = len(dates)
        # Regime-switching drift gives trends and pullbacks for the indicators to react to.
        drift = np.repeat(rng.normal(0.0004, 0.0015, n // 60 + 1), 60)[:n]
        ret = drift + rng.normal(0, 0.018, n)
        close = (10 + int(code[-3:]) % 90) * np.exp(np.cumsum(ret))
        open_ = close * (1 + rng.normal(0, 0.004, n))
        spread = np.abs(rng.normal(0, 0.008, n))
        df = pd.DataFrame({
            "date": dates,
            "open": open_,
            "high": np.maximum(open_, close) * (1 + spread),
            "low": np.minimum(open_, close) * (1 - spread),
            "close": close,
            "volume": rng.integers(1_000_000, 20_000_000, n).astype(float),
        })
        df["amount"] = df["volume"] * df["close"]
        df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
        return finalize_daily(df)
