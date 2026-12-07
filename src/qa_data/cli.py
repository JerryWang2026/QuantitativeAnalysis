from __future__ import annotations

import argparse
import sys

from qa_data.fetcher import fetch_daily, fetch_stock_list
from qa_data.sources import ADJUST_CHOICES, SOURCES
from qa_data.storage import FORMATS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qa-data", description="Fetch China A-share stock data")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source", choices=SOURCES, default="akshare")
    common.add_argument("--data-dir", help="Output directory (default: $QA_DATA_DIR or ./data)")
    common.add_argument("--refresh", action="store_true", help="Ignore cached file and refetch")
    common.add_argument("--no-save", action="store_true", help="Do not write to disk")

    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", parents=[common], help="Fetch the A-share stock list")
    p_list.add_argument("--format", choices=FORMATS, default="csv")

    p_daily = sub.add_parser("daily", parents=[common], help="Fetch daily OHLCV history")
    p_daily.add_argument("symbols", nargs="+", help="Stock codes, e.g. 000001 600519")
    p_daily.add_argument("--start", default="2015-01-01")
    p_daily.add_argument("--end", default=None, help="Default: today")
    p_daily.add_argument("--adjust", choices=ADJUST_CHOICES, default="qfq")
    p_daily.add_argument("--format", choices=FORMATS, default="parquet")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    save = not args.no_save
    if args.command == "list":
        df = fetch_stock_list(
            source=args.source, fmt=args.format, data_dir=args.data_dir,
            refresh=args.refresh, save=save,
        )
        print(f"{len(df)} stocks")
        print(df.head().to_string(index=False))
        return 0

    status = 0
    for symbol in args.symbols:
        try:
            df = fetch_daily(
                symbol, start=args.start, end=args.end, adjust=args.adjust, source=args.source,
                fmt=args.format, data_dir=args.data_dir, refresh=args.refresh, save=save,
            )
        except Exception as exc:  # keep going for remaining symbols
            print(f"{symbol}: error: {exc}", file=sys.stderr)
            status = 1
            continue
        print(f"{symbol}: {len(df)} rows")
        if not df.empty:
            print(df.tail(3).to_string(index=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
