"""Candidate screening rules.

Each rule maps a daily OHLCV frame to a boolean "hold" signal evaluated at the
close of each day. The backtester trades on the *next* bar, so signals never use
information from the bar they are traded on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from qa_data import indicators as ind


@dataclass(frozen=True)
class Strategy:
    name: str
    description: str
    fn: Callable[..., pd.Series] = field(repr=False)
    params: dict = field(default_factory=dict)

    def signal(self, df: pd.DataFrame) -> pd.Series:
        sig = self.fn(df["close"].astype(float), **self.params)
        return sig.fillna(False).astype(bool)


def _stateful(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Hold from an entry bar until an exit bar (exit wins on ties)."""
    state = pd.Series(float("nan"), index=entry.index)
    state[entry.fillna(False)] = 1.0
    state[exit_.fillna(False)] = 0.0
    return state.ffill().fillna(0.0).astype(bool)


def buy_and_hold(close: pd.Series) -> pd.Series:
    return pd.Series(True, index=close.index)


def ma_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    return ind.sma(close, fast) > ind.sma(close, slow)


def macd_trend(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    m = ind.macd(close, fast, slow, signal)
    return m["dif"] > m["dea"]


def rsi_reversion(close: pd.Series, window: int, low: float, high: float) -> pd.Series:
    r = ind.rsi(close, window)
    return _stateful(r < low, r > high)


def macd_rsi(close: pd.Series, rsi_window: int = 14, rsi_max: float = 70) -> pd.Series:
    """MACD bullish and RSI not overbought."""
    m = ind.macd(close)
    return (m["dif"] > m["dea"]) & (ind.rsi(close, rsi_window) < rsi_max)


def ma_macd(close: pd.Series, trend: int = 60) -> pd.Series:
    """Price above long MA (trend filter) and MACD bullish."""
    m = ind.macd(close)
    return (close > ind.sma(close, trend)) & (m["dif"] > m["dea"])


def ma_rsi_pullback(close: pd.Series, trend: int = 60, low: float = 40, high: float = 70) -> pd.Series:
    """Buy RSI dips while above the long MA; exit on RSI strength or trend break."""
    r = ind.rsi(close, 14)
    above = close > ind.sma(close, trend)
    return _stateful(above & (r < low), (r > high) | ~above)


def boll_reversion(close: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
    b = ind.bollinger(close, window, k)
    return _stateful(close < b["lower"], close > b["mid"])


def _build() -> dict[str, Strategy]:
    items = [
        Strategy("buy_and_hold", "Baseline: always hold", buy_and_hold),
        Strategy("ma_cross_5_20", "SMA5 > SMA20", ma_cross, {"fast": 5, "slow": 20}),
        Strategy("ma_cross_10_30", "SMA10 > SMA30", ma_cross, {"fast": 10, "slow": 30}),
        Strategy("ma_cross_20_60", "SMA20 > SMA60", ma_cross, {"fast": 20, "slow": 60}),
        Strategy("macd", "MACD DIF > DEA (12,26,9)", macd_trend),
        Strategy("rsi_30_70", "RSI14 < 30 buy, > 70 sell", rsi_reversion, {"window": 14, "low": 30, "high": 70}),
        Strategy("rsi_20_60", "RSI14 < 20 buy, > 60 sell", rsi_reversion, {"window": 14, "low": 20, "high": 60}),
        Strategy("rsi6_20_80", "RSI6 < 20 buy, > 80 sell", rsi_reversion, {"window": 6, "low": 20, "high": 80}),
        Strategy("macd_rsi70", "MACD bullish and RSI14 < 70", macd_rsi, {"rsi_max": 70}),
        Strategy("ma60_macd", "Close > SMA60 and MACD bullish", ma_macd, {"trend": 60}),
        Strategy("ma20_macd", "Close > SMA20 and MACD bullish", ma_macd, {"trend": 20}),
        Strategy("ma60_rsi_pullback", "Close > SMA60, buy RSI14 < 40, sell > 70 or trend break", ma_rsi_pullback),
        Strategy("boll_reversion", "Buy below lower Bollinger(20,2), sell above mid", boll_reversion),
    ]
    return {s.name: s for s in items}


STRATEGIES: dict[str, Strategy] = _build()


def get_strategy(name: str) -> Strategy:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}; choose from {', '.join(STRATEGIES)}") from None
