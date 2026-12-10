"""Vectorised long-only backtest of candidate rules over a stock universe.

Model: for every stock the rule's signal at day *t*'s close sets the position for
day *t+1* (fully in or out). Each stock gets equal weight, rebalanced daily.
Trading cost is charged per side on position changes. Ignores T+1, price
limits, suspensions and slippage, so real results will be worse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from qa_data.strategies import STRATEGIES, Strategy

TRADING_DAYS = 252
METRICS = ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate", "calmar")
BASELINE = "buy_and_hold"


@dataclass
class StockRun:
    returns: pd.Series  # daily strategy returns (after costs)
    trades: pd.DataFrame  # entry date, trade return
    exposure: pd.Series  # position held each day (0/1)


def run_stock(df: pd.DataFrame, strategy: Strategy, cost: float = 0.001) -> StockRun:
    df = df.sort_values("date").set_index("date")
    close = df["close"].astype(float)
    ret = close.pct_change().fillna(0.0)
    pos = strategy.signal(df.reset_index()).set_axis(df.index).shift(1, fill_value=False).astype(float)
    turnover = pos.diff().abs().fillna(pos)
    strat = pos * ret - cost * turnover

    seg = (pos != pos.shift()).cumsum()
    trades = []
    for _, idx in pos[pos == 1].groupby(seg[pos == 1]).groups.items():
        r = float((1 + strat.loc[idx]).prod())
        last = pos.index.get_loc(idx[-1])
        if last + 1 < len(pos):  # position was closed: include exit cost
            r *= 1 - cost
        trades.append((idx[0], r - 1))
    trades_df = pd.DataFrame(trades, columns=["entry", "return"])
    return StockRun(strat, trades_df, pos)


def metrics(daily: pd.Series, trade_returns: pd.Series | None = None) -> dict:
    daily = daily.dropna()
    n = len(daily)
    if n == 0:
        return {m: np.nan for m in METRICS} | {"trades": 0}
    equity = (1 + daily).cumprod()
    total = equity.iloc[-1] - 1
    annual = (1 + total) ** (TRADING_DAYS / n) - 1 if total > -1 else -1.0
    std = daily.std()
    sharpe = daily.mean() / std * np.sqrt(TRADING_DAYS) if std > 0 else np.nan
    mdd = float((equity / equity.cummax() - 1).min())
    tr = trade_returns.dropna() if trade_returns is not None else pd.Series(dtype=float)
    return {
        "sharpe": sharpe,
        "annual_return": annual,
        "total_return": total,
        "max_drawdown": mdd,
        "win_rate": float((tr > 0).mean()) if len(tr) else np.nan,
        "calmar": annual / abs(mdd) if mdd < 0 else np.nan,
        "trades": int(len(tr)),
    }


def split_date(
    prices: dict[str, pd.DataFrame], split: float | None, eval_start: pd.Timestamp | None = None
) -> pd.Timestamp | None:
    if not split or split >= 1:
        return None
    if not 0 < split < 1:
        raise ValueError("split must be in (0, 1)")
    dates = sorted(set().union(*(pd.to_datetime(df["date"]) for df in prices.values())))
    if eval_start is not None:
        dates = [d for d in dates if d >= eval_start]
    return pd.Timestamp(dates[int(len(dates) * split)])


def backtest(
    prices: dict[str, pd.DataFrame],
    strategies: Iterable[Strategy] | None = None,
    cost: float = 0.001,
    split: float | None = 0.7,
    eval_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return one row per (strategy, period) with portfolio-level metrics.

    ``eval_start`` excludes earlier bars from performance (they still warm up indicators).
    """
    prices = {s: df for s, df in prices.items() if df is not None and len(df) > 1}
    if not prices:
        raise ValueError("No price data to backtest")
    strategies = list(strategies or STRATEGIES.values())
    lo0 = pd.Timestamp(eval_start) if eval_start is not None else None
    cut = split_date(prices, split, lo0)
    periods = {"full": (lo0, None)}
    if cut is not None:
        periods = {"in_sample": (lo0, cut), "out_of_sample": (cut, None), **periods}

    rows = []
    for strat in strategies:
        runs = {sym: run_stock(df.assign(date=pd.to_datetime(df["date"])), strat, cost) for sym, df in prices.items()}
        wide = pd.DataFrame({s: r.returns for s, r in runs.items()}).sort_index()
        expo = pd.DataFrame({s: r.exposure for s, r in runs.items()}).sort_index()
        trades = pd.concat([r.trades for r in runs.values()], ignore_index=True)
        for period, (lo, hi) in periods.items():
            mask = pd.Series(True, index=wide.index)
            tmask = pd.Series(True, index=trades.index)
            if lo is not None:
                mask &= wide.index >= lo
                tmask &= trades["entry"] >= lo
            if hi is not None:
                mask &= wide.index < hi
                tmask &= trades["entry"] < hi
            daily = wide[mask].mean(axis=1, skipna=True)
            m = metrics(daily, trades.loc[tmask, "return"] if len(trades) else None)
            m["exposure"] = float(expo[mask].stack().mean()) if mask.any() else np.nan
            rows.append({"strategy": strat.name, "period": period,
                         "start": daily.index.min(), "end": daily.index.max(),
                         "n_stocks": wide.shape[1], **m})
    return pd.DataFrame(rows)


def rank(results: pd.DataFrame, metric: str = "sharpe", period: str | None = None) -> pd.DataFrame:
    """Rank strategies on ``period`` (default: in-sample if available) and attach out-of-sample metrics."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if period is None:
        period = "in_sample" if (results["period"] == "in_sample").any() else "full"
    sel = results[results["period"] == period].set_index("strategy")
    table = sel.drop(columns=["period", "start", "end"]).add_prefix(f"{period}_" if period != "full" else "")
    if period == "in_sample":
        oos = results[results["period"] == "out_of_sample"].set_index("strategy")
        cols = ["sharpe", "annual_return", "max_drawdown", "win_rate"]
        table = table.join(oos[cols].add_prefix("oos_"))
    key = f"{period}_{metric}" if period != "full" else metric
    # Higher is better for every metric (max_drawdown is negative, so closer to 0 ranks higher).
    table = table.sort_values(key, ascending=False, na_position="last")
    table.insert(0, "rank", range(1, len(table) + 1))
    return table.reset_index()


def best_strategy(ranked: pd.DataFrame) -> str:
    """Top-ranked rule, excluding the buy-and-hold baseline."""
    candidates = ranked[ranked["strategy"] != BASELINE]
    if candidates.empty:
        raise ValueError("No candidate strategies besides the baseline")
    return str(candidates.iloc[0]["strategy"])


def equity_curves(
    prices: dict[str, pd.DataFrame],
    strategies: Iterable[Strategy],
    cost: float = 0.001,
    eval_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Equal-weight portfolio equity (starting at 1) per strategy, one column each."""
    curves = {}
    for strat in strategies:
        wide = pd.DataFrame({
            sym: run_stock(df.assign(date=pd.to_datetime(df["date"])), strat, cost).returns
            for sym, df in prices.items() if df is not None and len(df) > 1
        }).sort_index()
        if eval_start is not None:
            wide = wide[wide.index >= pd.Timestamp(eval_start)]
        curves[strat.name] = (1 + wide.mean(axis=1, skipna=True).fillna(0.0)).cumprod()
    return pd.DataFrame(curves)
