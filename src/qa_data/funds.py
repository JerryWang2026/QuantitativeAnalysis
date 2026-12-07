"""Find funds/ETFs that hold a set of stocks (AkShare / Sina fund holdings)."""

from __future__ import annotations

import logging
import re

import pandas as pd

log = logging.getLogger(__name__)

_RENAME = {
    "基金名称": "fund_name",
    "基金代码": "fund_code",
    "持仓数量": "shares",
    "持股市值": "market_value",
    "占净值比例": "weight_pct",
    "截止日期": "report_date",
}
HOLDER_COLUMNS = ["fund_code", "fund_name", "weight_pct", "market_value", "report_date"]


def fund_holders(symbol: str, client=None) -> pd.DataFrame:
    """Funds holding ``symbol``, keeping each fund's most recent report."""
    if client is None:
        import akshare as client  # noqa: PLC0415
    df = client.stock_fund_stock_holder(symbol=symbol).rename(columns=_RENAME)
    if df.empty:
        return pd.DataFrame(columns=HOLDER_COLUMNS)
    df["fund_code"] = df["fund_code"].astype(str).str.zfill(6)
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df["weight_pct"] = pd.to_numeric(df["weight_pct"], errors="coerce")
    df["market_value"] = pd.to_numeric(df["market_value"], errors="coerce")
    df = df.sort_values("report_date").drop_duplicates("fund_code", keep="last")
    return df[HOLDER_COLUMNS].reset_index(drop=True)


def recommend_funds(
    symbols: list[str],
    top: int = 10,
    client=None,
    names: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Rank funds by how many of ``symbols`` they hold, then by combined NAV weight."""
    names = names or {}
    frames = []
    for sym in symbols:
        try:
            h = fund_holders(sym, client=client)
        except Exception as exc:
            log.warning("fund holders unavailable for %s: %s", sym, exc)
            continue
        if not h.empty:
            frames.append(h.assign(symbol=sym))
    cols = ["fund_code", "fund_name", "share_class_codes", "is_etf", "picks_held", "total_weight_pct", "holdings", "latest_report"]
    if not frames:
        return pd.DataFrame(columns=cols)
    allh = pd.concat(frames, ignore_index=True)
    allh["label"] = allh.apply(
        lambda r: f"{r.symbol}{names.get(r.symbol, '')}({r.weight_pct:.2f}%)", axis=1
    )
    # Collapse share classes (e.g. 基金A / 基金C) that hold the same portfolio.
    allh["base_name"] = allh["fund_name"].map(lambda n: re.sub(r"(?<=[^A-Za-z])[A-Z]$", "", n))
    allh = allh.sort_values("fund_code")
    first = allh.drop_duplicates("base_name")[["base_name", "fund_code", "fund_name"]]
    first["share_class_codes"] = first["base_name"].map(
        allh.groupby("base_name")["fund_code"].agg(lambda s: ",".join(sorted(set(s))))
    )
    allh = allh.drop_duplicates(["base_name", "symbol"])
    g = allh.groupby("base_name", as_index=False).agg(
        picks_held=("symbol", "nunique"),
        total_weight_pct=("weight_pct", "sum"),
        holdings=("label", lambda s: ", ".join(s)),
        latest_report=("report_date", "max"),
    )
    g = g.merge(first, on="base_name")
    g["is_etf"] = g["fund_name"].str.contains("ETF", case=False)
    g = g.sort_values(["picks_held", "total_weight_pct"], ascending=False).head(top)
    return g[cols].reset_index(drop=True)
