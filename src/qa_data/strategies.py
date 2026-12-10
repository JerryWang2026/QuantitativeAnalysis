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


def macd_rsi(close: pd.Series, rsi_window: int = 14, rsi_max: float = 70,
             fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """MACD bullish and RSI not overbought."""
    m = ind.macd(close, fast, slow, signal)
    return (m["dif"] > m["dea"]) & (ind.rsi(close, rsi_window) < rsi_max)


def ma_macd(close: pd.Series, trend: int = 60, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """Price above long MA (trend filter) and MACD bullish."""
    m = ind.macd(close, fast, slow, signal)
    return (close > ind.sma(close, trend)) & (m["dif"] > m["dea"])


def ma_rsi_pullback(close: pd.Series, trend: int = 60, low: float = 40, high: float = 70,
                    rsi_window: int = 14) -> pd.Series:
    """Buy RSI dips while above the long MA; exit on RSI strength or trend break."""
    r = ind.rsi(close, rsi_window)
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


@dataclass(frozen=True)
class Template:
    """A parameterised rule family; ``defaults`` lists every tunable parameter."""

    label: str
    fn: Callable[..., pd.Series] = field(repr=False)
    defaults: dict
    describe: Callable[[dict], str] = field(repr=False)


TEMPLATES: dict[str, Template] = {
    "ma_cross": Template("均线交叉", ma_cross, {"fast": 5, "slow": 20},
                         lambda p: f"SMA{p['fast']} > SMA{p['slow']}"),
    "macd": Template("MACD 趋势", macd_trend, {"fast": 12, "slow": 26, "signal": 9},
                     lambda p: f"MACD({p['fast']},{p['slow']},{p['signal']}) DIF > DEA"),
    "rsi": Template("RSI 反转", rsi_reversion, {"window": 14, "low": 30, "high": 70},
                    lambda p: f"RSI{p['window']} < {p['low']:g} 买入, > {p['high']:g} 卖出"),
    "macd_rsi": Template("MACD + RSI 过滤", macd_rsi,
                         {"fast": 12, "slow": 26, "signal": 9, "rsi_window": 14, "rsi_max": 70},
                         lambda p: f"MACD({p['fast']},{p['slow']},{p['signal']}) 多头且 RSI{p['rsi_window']} < {p['rsi_max']:g}"),
    "ma_macd": Template("均线趋势 + MACD", ma_macd, {"trend": 60, "fast": 12, "slow": 26, "signal": 9},
                        lambda p: f"收盘 > SMA{p['trend']} 且 MACD({p['fast']},{p['slow']},{p['signal']}) 多头"),
    "ma_rsi_pullback": Template("均线趋势 + RSI 回调", ma_rsi_pullback,
                                {"trend": 60, "rsi_window": 14, "low": 40, "high": 70},
                                lambda p: f"收盘 > SMA{p['trend']} 时 RSI{p['rsi_window']} < {p['low']:g} 买入, > {p['high']:g} 或跌破均线卖出"),
    "boll": Template("布林带回归", boll_reversion, {"window": 20, "k": 2.0},
                     lambda p: f"跌破布林下轨({p['window']},{p['k']:g}) 买入, 回到中轨卖出"),
}


def make_strategy(kind: str, name: str | None = None, **params) -> Strategy:
    """Build a rule from a template with custom parameters (unspecified ones use defaults)."""
    if kind not in TEMPLATES:
        raise ValueError(f"Unknown rule type {kind!r}; choose from {', '.join(TEMPLATES)}")
    t = TEMPLATES[kind]
    unknown = set(params) - set(t.defaults)
    if unknown:
        raise ValueError(f"{kind} does not accept {sorted(unknown)}; parameters: {sorted(t.defaults)}")
    p = {**t.defaults, **params}
    for a, b in (("fast", "slow"), ("low", "high")):
        if a in p and b in p and p[a] >= p[b]:
            raise ValueError(f"{a} ({p[a]}) must be smaller than {b} ({p[b]})")
    if name is None:
        name = kind + "_" + "_".join(f"{v:g}" if isinstance(v, float) else str(v) for v in p.values())
    return Strategy(name, t.describe(p), t.fn, p)
