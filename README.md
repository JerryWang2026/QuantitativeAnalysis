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

## Python usage

```python
from qa_data import fetch_daily, fetch_stock_list

df = fetch_daily("000001", start="2024-01-01", end="2024-06-30", adjust="qfq")
stocks = fetch_stock_list()
```

## Project layout

```
src/qa_data/
  sources/      # DataSource protocol + AkShare / Tushare implementations
  fetcher.py    # fetch_daily / fetch_stock_list with caching
  storage.py    # CSV / Parquet save & load
  cli.py        # `qa-data` command
tests/          # offline tests (data sources are mocked)
```

## Tests

```bash
pytest
```
