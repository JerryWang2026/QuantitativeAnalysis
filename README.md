# QuantitativeAnalysis

For China Stock analysis. The `qa-data` package fetches and caches China A-share stock data.

- **AkShare** (default, free, no token). Tries East Money first; if that fails (for example when East Money rate-limits your IP) it falls back to Sina.
- **Tushare Pro** (optional). Needs a token in the `TUSHARE_TOKEN` environment variable.

Daily bars always come back with the same columns: `date, open, high, low, close, volume, amount`. Volume is in shares and amount is in CNY.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'          # add ,tushare for Tushare support: '.[dev,tushare]'
```

## CLI usage

```bash
# Stock list (code + name) -> data/akshare/stock_list.csv
qa-data list

# Daily history, forward-adjusted (qfq), saved as Parquet under data/akshare/daily/
qa-data daily 000001 600519 --start 2023-01-01 --end 2024-12-31

# Options
qa-data daily 000001 --adjust hfq        # qfq | hfq | none
qa-data daily 000001 --format csv        # csv | parquet
qa-data daily 000001 --refresh           # ignore cached file and refetch
qa-data daily 000001 --no-save           # print only
TUSHARE_TOKEN=xxx qa-data daily 000001 --source tushare
```

The output directory defaults to `./data`. Change it with `--data-dir` or the `QA_DATA_DIR` environment variable. If a file for the same symbol, date range and adjustment already exists, it is reused instead of being fetched again.

## Technical-indicator screener and backtests

The indicators are MA, EMA, MACD, RSI and Bollinger Bands. The workflow is:

1. **Candidate rules.** `qa-data strategies` lists them: MA crosses, MACD, RSI mean reversion (several parameter sets), MACD+RSI, MA trend + MACD, MA trend + RSI pullback, Bollinger reversion, plus a `buy_and_hold` baseline.
2. **Backtest.** Every rule runs over a stock universe and is compared on Sharpe, annual and total return, max drawdown, trade win rate, Calmar ratio and number of trades.
   - The date range is split into in-sample and out-of-sample periods (`--split 0.7`).
   - Rules are ranked on the in-sample period. The out-of-sample columns show whether the ranking holds up on later data.
3. **Screen.** The best rule (the `buy_and_hold` baseline is never chosen) is applied to the latest bar of each stock. Stocks currently in signal are listed, with recently triggered signals first.
4. **Funds.** For the picked stocks, funds and ETFs that hold them are found through AkShare fund holdings (Sina). They are ranked by how many picks they hold, then by combined NAV weight. A/C share classes are merged into one row.

```bash
qa-data backtest --sample 40 --start 2018-01-01             # random 40 SH/SZ non-ST stocks
qa-data backtest 000001 600519 000858 --metric calmar --cost 0.0015
qa-data screen --sample 40 --funds                          # backtest -> best rule -> screen -> funds
qa-data screen --sample 300 --strategy macd_rsi70 --funds   # skip backtest, use a given rule
qa-data funds 600519 000858                                 # funds holding given stocks
```

Results are written to `results/` as CSV by default; change this with `--output`. When the screen runs a backtest, it also saves the comparison as `<output>_backtest.csv` and the fund list as `<output>_funds.csv`. Price data is cached under `data/`, so re-running uses saved files.

**How the backtest works:** long-only. Each day's closing signal decides the position for the next day. Stocks are equal-weighted and rebalanced daily. A cost is charged on each buy and each sell (`--cost`, default 0.1%).

A real sample run on 39 stocks, 2018 to 2026-12, is saved in [`reports/`](reports/). In that run the in-sample winner (`rsi_20_60`, Sharpe 0.84) had an out-of-sample Sharpe of -0.09, versus 0.61 for buy-and-hold. This is a concrete example of overfitting.

> ⚠️ **Risk notice / 风险提示**
> - The best rule is picked from many candidates on a small sample of past data. That is overfitting, so results may not persist. Check the `oos_*` columns, use larger samples, and be sceptical of small differences.
> - The simulation ignores T+1, daily price limits, suspensions, slippage and survivorship bias (the stock list only contains currently listed stocks). Forward-adjusted (qfq) prices are used.
> - Fund holdings come from periodic reports and are often months out of date.
> - **This is for research and learning only. It is not investment advice. 本项目仅供研究学习，不构成任何投资建议。**

## Single-stock analysis report

`scripts/analyze_stock.py` writes a Chinese Markdown report and PNG charts for one stock. It needs the `report` extra: `pip install -e '.[report]'`.

The report covers:
- price overview
- MA, MACD and RSI readings
- a backtest of every rule on that stock, compared with buy-and-hold, including the out-of-sample check
- the current signal of each rule
- the funds that hold the stock

```bash
python scripts/analyze_stock.py 600519 --years 3 --out reports
```

Example: [贵州茅台 600519 分析](reports/600519_analysis.md).

## Python usage

```python
from qa_data import fetch_daily, fetch_stock_list

df = fetch_daily("000001", start="2024-01-01", end="2024-06-30", adjust="qfq")
stocks = fetch_stock_list()

from qa_data.backtest import backtest, rank, best_strategy
from qa_data.screener import screen
from qa_data.strategies import get_strategy
from qa_data.universe import load_prices

prices = load_prices(["000001", "600519", "000858"], start="2018-01-01")
ranked = rank(backtest(prices, split=0.7), metric="sharpe")
picks = screen(prices, get_strategy(best_strategy(ranked)))
```

## Project layout

```
src/qa_data/
  sources/      # DataSource protocol + AkShare / Tushare implementations
  fetcher.py    # fetch_daily / fetch_stock_list with caching
  indicators.py # SMA / EMA / MACD / RSI / Bollinger
  strategies.py # candidate screening rules
  backtest.py   # vectorised backtest, metrics, in/out-of-sample ranking
  screener.py   # apply a rule to the latest bars
  funds.py      # funds/ETFs holding the picked stocks
  universe.py   # stock sampling and price loading
scripts/analyze_stock.py  # single-stock Chinese report + charts
  storage.py    # CSV / Parquet save & load
  cli.py        # `qa-data` command
tests/          # offline tests (data sources are mocked)
```

## Tests

```bash
pytest
```
