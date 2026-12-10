from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from qa_data.backtest import METRICS, backtest, best_strategy, rank
from qa_data.fetcher import fetch_daily, fetch_stock_list
from qa_data.funds import recommend_funds
from qa_data.screener import screen
from qa_data.search import AmbiguousSymbol, SymbolNotFound, lookup, resolve_symbols
from qa_data.sources import ADJUST_CHOICES, SOURCES, get_source
from qa_data.storage import FORMATS
from qa_data.strategies import STRATEGIES, get_strategy
from qa_data.universe import load_prices, resolve_universe

DISCLAIMER = (
    "Risk notice: backtests are on historical data and a limited sample; the best rule is "
    "selected from many candidates, so results are prone to overfitting and may not persist. "
    "Costs model ignores T+1, price limits, suspensions and slippage. "
    "This is for research only and is NOT investment advice."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qa-data", description="Fetch China A-share stock data")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source", choices=SOURCES, default="akshare")
    common.add_argument("--data-dir", help="Output directory (default: $QA_DATA_DIR or ./data)")
    common.add_argument("--refresh", action="store_true", help="Ignore cached file and refetch")
    common.add_argument("-v", "--verbose", action="store_true", help="Show progress logs")

    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", parents=[common], help="Fetch the A-share stock list")
    p_list.add_argument("--format", choices=FORMATS, default="csv")
    p_list.add_argument("--no-save", action="store_true", help="Do not write to disk")

    p_daily = sub.add_parser("daily", parents=[common], help="Fetch daily OHLCV history")
    p_daily.add_argument("symbols", nargs="+", help="Stock codes or names, e.g. 000001 600519 茅台")
    p_daily.add_argument("--start", default="2015-01-01")
    p_daily.add_argument("--end", default=None, help="Default: today")
    p_daily.add_argument("--adjust", choices=ADJUST_CHOICES, default="qfq")
    p_daily.add_argument("--format", choices=FORMATS, default="parquet")
    p_daily.add_argument("--no-save", action="store_true", help="Do not write to disk")

    sub.add_parser("strategies", help="List candidate screening rules")

    universe = argparse.ArgumentParser(add_help=False, parents=[common])
    universe.add_argument("symbols", nargs="*", help="Stock codes or names (or use --sample)")
    universe.add_argument("--sample", type=int, help="Randomly sample N SH/SZ non-ST stocks")
    universe.add_argument("--seed", type=int, default=42)
    universe.add_argument("--start", default="2018-01-01")
    universe.add_argument("--end", default=None, help="Default: today")
    universe.add_argument("--adjust", choices=ADJUST_CHOICES, default="qfq")

    bt = argparse.ArgumentParser(add_help=False)
    bt.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), help="Default: all")
    bt.add_argument("--cost", type=float, default=0.001, help="Cost per side (default 0.1%%)")
    bt.add_argument("--split", type=float, default=0.7,
                    help="In-sample fraction; rules are ranked in-sample (0 or 1 disables)")
    bt.add_argument("--metric", choices=METRICS, default="sharpe")

    p_bt = sub.add_parser("backtest", parents=[universe, bt], help="Compare rules by backtest")
    p_bt.add_argument("--output", help="CSV path (default: results/backtest_<today>.csv)")

    p_sc = sub.add_parser("screen", parents=[universe, bt],
                          help="Screen stocks with a rule (default: best rule from a backtest)")
    p_sc.add_argument("--strategy", choices=list(STRATEGIES), help="Skip backtest and use this rule")
    p_sc.add_argument("--fresh-days", type=int, default=5)
    p_sc.add_argument("--top", type=int, default=20)
    p_sc.add_argument("--funds", action="store_true", help="Also recommend funds holding the picks")
    p_sc.add_argument("--fund-top", type=int, default=10)
    p_sc.add_argument("--output", help="CSV path (default: results/screen_<today>.csv)")

    p_f = sub.add_parser("funds", help="Recommend funds that hold the given stocks")
    p_f.add_argument("symbols", nargs="+", help="Stock codes or names")
    p_f.add_argument("--top", type=int, default=10)
    p_f.add_argument("--output", help="Optional CSV path")
    p_f.add_argument("-v", "--verbose", action="store_true")
    p_s = sub.add_parser("search", parents=[common],
                         help="Fuzzy-find a stock by code, name or pinyin and show its latest data")
    p_s.add_argument("query", nargs="+", help="e.g. 茅台, 贵州茅台, 600519, gzmt")
    p_s.add_argument("--days", type=int, default=10, help="Recent daily bars to show (default 10)")
    p_s.add_argument("--limit", type=int, default=10, help="Max candidates to list")
    p_s.add_argument("--adjust", choices=ADJUST_CHOICES, default="qfq")

    p_ui = sub.add_parser("ui", help="Open the web UI (needs: pip install -e '.[ui]')")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--headless", action="store_true", help="Do not open a browser window")
    return parser


def run_ui(port: int = 8501, headless: bool = False) -> int:
    import subprocess  # noqa: PLC0415

    app = Path(__file__).with_name("app.py")
    theme = {"base": "light", "primaryColor": "#0071e3", "backgroundColor": "#f5f5f7",
             "secondaryBackgroundColor": "#ffffff", "textColor": "#1d1d1f"}
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port), "--server.address", "localhost",
           "--browser.gatherUsageStats", "false", "--server.headless", str(headless).lower(),
           "--client.toolbarMode", "minimal",
           *[f"--theme.{k}={v}" for k, v in theme.items()]]
    return subprocess.call(cmd)


def _default_output(prefix: str) -> Path:
    return Path("results") / f"{prefix}_{date.today():%Y%m%d}.csv"


def _write(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.4f")
    return path


def _print(df: pd.DataFrame, cols: list[str] | None = None) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print((df[cols] if cols else df).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def _load(args):
    src = get_source(args.source)
    if args.symbols:
        args.symbols = resolve_symbols(args.symbols, src, args.data_dir)
    symbols, names = resolve_universe(args.symbols, args.sample, args.seed, src, args.data_dir)
    print(f"Loading {len(symbols)} stocks {args.start} .. {args.end or 'today'} ...", file=sys.stderr)
    prices = load_prices(symbols, args.start, args.end, args.adjust, src, args.data_dir, args.refresh)
    if not prices:
        raise SystemExit("No price data loaded")
    print(f"Loaded {len(prices)}/{len(symbols)} stocks", file=sys.stderr)
    return prices, names


def _run_backtest(args, prices) -> tuple[pd.DataFrame, str]:
    strategies = [get_strategy(n) for n in args.strategies] if args.strategies else None
    results = backtest(prices, strategies, cost=args.cost, split=args.split or None)
    ranked = rank(results, args.metric)
    return ranked, best_strategy(ranked)


RANK_COLS = ["rank", "strategy", "in_sample_sharpe", "in_sample_annual_return",
             "in_sample_max_drawdown", "in_sample_win_rate", "in_sample_trades",
             "oos_sharpe", "oos_annual_return", "oos_max_drawdown", "oos_win_rate"]


def _show_ranked(ranked: pd.DataFrame, best: str) -> None:
    cols = [c for c in RANK_COLS if c in ranked.columns]
    if len(cols) < 3:  # no in/out-of-sample split
        cols = ["rank", "strategy", "sharpe", "annual_return", "max_drawdown", "win_rate", "trades"]
    _print(ranked, cols)
    print(f"\nBest rule (excluding buy_and_hold baseline): {best} - {STRATEGIES[best].description}")
    idx = ranked.set_index("strategy")
    if "oos_sharpe" in idx.columns:
        msg = f"Out-of-sample Sharpe of best rule: {idx.at[best, 'oos_sharpe']:.3f}"
        if "buy_and_hold" in idx.index:
            base = idx.at["buy_and_hold", "oos_sharpe"]
            msg += f" (buy_and_hold: {base:.3f})"
            if not idx.at[best, "oos_sharpe"] > base:
                msg += "\nWARNING: best in-sample rule did not beat buy_and_hold out-of-sample (likely overfit)."
        print(msg)


def _fmt_pct(x: float) -> str:
    return "—" if pd.isna(x) else f"{x * 100:+.2f}%"


def _run_search(args) -> int:
    query = " ".join(args.query)
    res = lookup(query, source=args.source, adjust=args.adjust, data_dir=args.data_dir,
                 limit=args.limit)
    cands = res["candidates"]
    if cands.empty:
        print(f"No stock matches {query!r}")
        return 1
    if res["symbol"] is None:
        print(f"{len(cands)} matches for {query!r} (refine the query or use a code):")
        _print(cands[["symbol", "name", "match"]])
        return 0
    sym, name, snap, bars = res["symbol"], res["name"], res["snapshot"], res["bars"]
    print(f"{sym} {name}")
    if not snap:
        print("No daily data")
        return 1
    print(f"  {snap['date']}  close {snap['close']:.2f}  ({_fmt_pct(snap['change_pct'])})  "
          f"open {snap['open']:.2f}  high {snap['high']:.2f}  low {snap['low']:.2f}")
    print(f"  returns   5d {_fmt_pct(snap['ret_5d'])}  20d {_fmt_pct(snap['ret_20d'])}  "
          f"60d {_fmt_pct(snap['ret_60d'])}   52w range {snap['low_52w']:.2f} - {snap['high_52w']:.2f}")
    print(f"  MA5 {snap['ma5']:.2f}  MA20 {snap['ma20']:.2f}  MA60 {snap['ma60']:.2f}   "
          f"RSI6 {snap['rsi6']:.1f}  RSI14 {snap['rsi14']:.1f}   "
          f"MACD DIF {snap['dif']:.2f} DEA {snap['dea']:.2f} hist {snap['macd_hist']:+.2f}")
    if len(cands) > 1:
        others = "、".join(f"{s} {n}" for s, n in zip(cands["symbol"][1:4], cands["name"][1:4]))
        print(f"  (other matches: {others})")
    if args.days > 0:
        print()
        bars = bars.sort_values("date")
        bars = bars.assign(**{"chg%": bars["close"].astype(float).pct_change() * 100,
                              "volume": bars["volume"].astype("int64")})
        _print(bars.tail(args.days), ["date", "open", "high", "low", "close", "volume", "chg%"])
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
                        format="%(message)s", stream=sys.stderr)
    try:
        return _dispatch(args)
    except AmbiguousSymbol as exc:
        print(f"{exc.query!r} matches several stocks, please be more specific:", file=sys.stderr)
        print(exc.candidates[["symbol", "name"]].to_string(index=False), file=sys.stderr)
        return 2
    except SymbolNotFound as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _dispatch(args) -> int:
    if args.command == "search":
        return _run_search(args)

    if args.command == "list":
        df = fetch_stock_list(source=args.source, fmt=args.format, data_dir=args.data_dir,
                              refresh=args.refresh, save=not args.no_save)
        print(f"{len(df)} stocks")
        print(df.head().to_string(index=False))
        return 0

    if args.command == "daily":
        status = 0
        for symbol in resolve_symbols(args.symbols, args.source, args.data_dir):
            try:
                df = fetch_daily(symbol, start=args.start, end=args.end, adjust=args.adjust,
                                 source=args.source, fmt=args.format, data_dir=args.data_dir,
                                 refresh=args.refresh, save=not args.no_save)
            except Exception as exc:  # keep going for remaining symbols
                print(f"{symbol}: error: {exc}", file=sys.stderr)
                status = 1
                continue
            print(f"{symbol}: {len(df)} rows")
            if not df.empty:
                print(df.tail(3).to_string(index=False))
        return status

    if args.command == "ui":
        return run_ui(args.port, args.headless)

    if args.command == "strategies":
        for s in STRATEGIES.values():
            print(f"{s.name:20s} {s.description}")
        return 0

    if args.command == "funds":
        funds = recommend_funds(resolve_symbols(args.symbols), top=args.top)
        _print(funds) if not funds.empty else print("No fund holdings found")
        if args.output:
            print(f"Saved {_write(funds, args.output)}")
        print("\n" + DISCLAIMER)
        return 0

    prices, names = _load(args)

    if args.command == "backtest":
        ranked, best = _run_backtest(args, prices)
        _show_ranked(ranked, best)
        print(f"\nSaved {_write(ranked, args.output or _default_output('backtest'))}")
        print("\n" + DISCLAIMER)
        return 0

    # screen
    out = Path(args.output) if args.output else _default_output("screen")
    if args.strategy:
        best = args.strategy
    else:
        ranked, best = _run_backtest(args, prices)
        _show_ranked(ranked, best)
        print(f"Saved {_write(ranked, out.with_name(out.stem + '_backtest.csv'))}")
    picks = screen(prices, get_strategy(best), names, fresh_days=args.fresh_days).head(args.top)
    print(f"\nScreen with {best}: {len(picks)} stocks in signal")
    if not picks.empty:
        _print(picks)
    print(f"Saved {_write(picks, out)}")
    if args.funds and not picks.empty:
        funds = recommend_funds(picks["symbol"].tolist(), top=args.fund_top, names=names)
        print("\nFunds holding the picks:")
        _print(funds) if not funds.empty else print("No fund holdings found")
        print(f"Saved {_write(funds, out.with_name(out.stem + '_funds.csv'))}")
    print("\n" + DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
