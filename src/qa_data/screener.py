"""Apply a rule to the latest bar of each stock."""

from __future__ import annotations

import pandas as pd

from qa_data import indicators as ind
from qa_data.strategies import Strategy


def _run_length(sig: pd.Series) -> int:
    """Number of consecutive True values at the end of ``sig``."""
    if not sig.iloc[-1]:
        return 0
    falses = (~sig).to_numpy().nonzero()[0]
    return len(sig) - (falses[-1] + 1 if len(falses) else 0)


def screen(
    prices: dict[str, pd.DataFrame],
    strategy: Strategy,
    names: dict[str, str] | None = None,
    fresh_days: int = 5,
) -> pd.DataFrame:
    """Stocks whose rule is "hold" on the latest common trading day.

    ``fresh`` marks signals that switched on within ``fresh_days`` bars; those
    are listed first (newest first). Stale stocks (e.g. suspended) are skipped.
    """
    names = names or {}
    latest = max(pd.to_datetime(df["date"]).max() for df in prices.values())
    rows = []
    for sym, df in prices.items():
        df = df.assign(date=pd.to_datetime(df["date"])).sort_values("date").reset_index(drop=True)
        if df["date"].iloc[-1] != latest:
            continue
        sig = strategy.signal(df)
        days = _run_length(sig)
        if days == 0:
            continue
        close = df["close"].astype(float)
        rows.append({
            "symbol": sym,
            "name": names.get(sym, ""),
            "date": latest.date(),
            "close": close.iloc[-1],
            "days_in_signal": days,
            "fresh": days <= fresh_days,
            "rsi14": ind.rsi(close).iloc[-1],
            "macd_hist": ind.macd(close)["hist"].iloc[-1],
            "ret_20d": close.iloc[-1] / close.iloc[-21] - 1 if len(close) > 20 else float("nan"),
        })
    cols = ["symbol", "name", "date", "close", "days_in_signal", "fresh", "rsi14", "macd_hist", "ret_20d"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["fresh", "days_in_signal"], ascending=[False, True]).reset_index(drop=True)
