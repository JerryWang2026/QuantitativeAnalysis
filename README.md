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

## Fuzzy stock search

Look up a stock by code, full or partial Chinese name, full pinyin or pinyin initials. Full-width characters, spaces and `sh`/`.SH` prefixes and suffixes are ignored. The stock list is cached locally on the first lookup.

```bash
qa-data search 茅台        # also: 贵州茅台, 600519, sh600519, gzmt, guizhoumaotai
qa-data search 平安        # several matches -> lists candidates (平安银行, 中国平安, ...)
qa-data search gzmt --days 20
```

When there is one clear match, `search` prints:
- the latest quote: close, daily change, open, high and low
- 5/20/60-day returns and the 52-week range
- MA5/20/60, RSI6/14 and MACD (DIF, DEA, histogram)
- the last `--days` daily bars

`daily`, `funds`, `backtest` and `screen` also accept names, e.g. `qa-data daily 茅台 宁德时代`. An ambiguous name exits with code 2 and lists the candidates.

In Python:

```python
from qa_data.search import lookup, resolve_symbol
resolve_symbol("茅台", fetch_stock_list())   # '600519'
res = lookup("gzmt")                          # candidates, symbol, bars, snapshot
```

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

## Web UI (Apple-style)

A local, Apple-style web interface built with Streamlit and Plotly. All parameters can be customised.

```bash
pip install -e '.[ui]'
qa-data ui              # opens http://localhost:8501 (bound to localhost only)
qa-data ui --port 8600 --headless
```

The interface has five pages:

- **个股分析** (single stock): type a code, name or pinyin (e.g. 茅台 or gzmt); several matches show a picker. The page draws a candlestick, MA, MACD, RSI and Bollinger bands. Indicator periods are adjustable. Every rule is backtested on that stock and compared with buy-and-hold.
- **规则库** (rule library): add, edit and delete screening rules. Rules are built from 7 templates: MA cross, MACD, RSI, MACD+RSI, MA+MACD, MA pullback with RSI, and Bollinger. Parameters are validated, for example fast < slow.
- **策略回测** (backtest): choose the stock universe (a custom list of codes, or a random sample of N stocks with a seed), the in-sample / out-of-sample split and the ranking metric. The page shows the ranking table, equity curves, a CSV download, and a plain-Chinese **解读** (interpretation) card: what each rule means, how to read each metric and the equity curve, and this run's conclusion (did the winner beat buy-and-hold out of sample, overfitting and low-trade-count warnings). The text is generated by `qa_data.explain`.
- **每日选股** (daily screen): screen the universe with the chosen rule (by default the backtest winner) and see "new signal" flags.
- **相关基金** (funds): funds that hold the selected stocks.

The sidebar sets the data source, price adjustment, date range and trading cost.

For offline self-testing, pick the **`demo`** data source. It generates deterministic simulated prices and needs no network. Fund lookup always uses AkShare and needs network access.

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
  sources/      # DataSource protocol + AkShare / Tushare / offline demo
  fetcher.py    # fetch_daily / fetch_stock_list with caching
  indicators.py # SMA / EMA / MACD / RSI / Bollinger
  strategies.py # candidate screening rules + parameterised templates
  backtest.py   # vectorised backtest, metrics, in/out-of-sample ranking
  screener.py   # apply a rule to the latest bars
  search.py     # fuzzy lookup by code / name / pinyin + latest snapshot
  funds.py      # funds/ETFs holding the picked stocks
  universe.py   # stock sampling and price loading
  storage.py    # CSV / Parquet save & load
  cli.py        # `qa-data` command
  app.py        # Apple-style Streamlit web UI (`qa-data ui`)
scripts/analyze_stock.py  # single-stock Chinese report + charts
tests/          # offline tests (data sources are mocked)
```

## Tests

```bash
pytest
```
