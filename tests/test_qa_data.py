import pandas as pd
import pytest

from qa_data import cli
from qa_data.fetcher import fetch_daily, fetch_stock_list
from qa_data.sources.akshare_source import AkShareSource
from qa_data.sources.base import DAILY_COLUMNS, normalize_symbol
from qa_data.sources.tushare_source import TushareSource, to_ts_code


class FakeAk:
    def __init__(self):
        self.calls = []

    def stock_info_a_code_name(self):
        return pd.DataFrame({"code": ["000001", "600519"], "name": ["平安银行", "贵州茅台"]})

    def stock_zh_a_hist(self, **kwargs):
        self.calls.append(kwargs)
        return pd.DataFrame(
            {
                "日期": ["2024-01-03", "2024-01-02"],
                "股票代码": ["000001", "000001"],
                "开盘": [9.1, 9.0],
                "收盘": [9.2, 9.1],
                "最高": [9.3, 9.2],
                "最低": [9.0, 8.9],
                "成交量": [1000, 2000],
                "成交额": [9.2e5, 1.8e6],
                "涨跌幅": [1.1, 0.5],
            }
        )


@pytest.mark.parametrize("raw", ["000001", "sz000001", "000001.SZ", " 000001 "])
def test_normalize_symbol(raw):
    assert normalize_symbol(raw) == "000001"


def test_normalize_symbol_rejects_garbage():
    with pytest.raises(ValueError):
        normalize_symbol("ABC")


@pytest.mark.parametrize(
    "code,expected", [("600519", "600519.SH"), ("000001", "000001.SZ"), ("830799", "830799.BJ")]
)
def test_to_ts_code(code, expected):
    assert to_ts_code(code) == expected


@pytest.mark.parametrize("adjust,ak_adjust", [("qfq", "qfq"), ("hfq", "hfq"), ("none", "")])
def test_akshare_daily_normalizes(adjust, ak_adjust):
    fake = FakeAk()
    df = AkShareSource(client=fake).daily("sz000001", "2024-01-01", "20240105", adjust)
    assert fake.calls[0]["adjust"] == ak_adjust
    assert fake.calls[0]["symbol"] == "000001"
    assert fake.calls[0]["start_date"] == "20240101"
    assert list(df.columns) == DAILY_COLUMNS
    assert df["date"].is_monotonic_increasing
    assert df["volume"].tolist() == [200000, 100000]  # lots -> shares


class RateLimitedAk(FakeAk):
    def stock_zh_a_hist_em(self, **kwargs):
        raise ConnectionError("rate limited")

    def stock_zh_a_hist_sina(self, **kwargs):
        self.calls.append(kwargs)
        return pd.DataFrame(
            {
                "date": ["2024-01-02"], "open": [9.0], "high": [9.2], "low": [8.9],
                "close": [9.1], "volume": [200000.0], "amount": [1.8e6], "turnover": [0.01],
            }
        )


def test_akshare_falls_back_to_sina():
    fake = RateLimitedAk()
    df = AkShareSource(client=fake).daily("600519", "2024-01-01", "2024-01-05", "qfq")
    assert fake.calls[0]["symbol"] == "sh600519"
    assert list(df.columns) == DAILY_COLUMNS
    assert df["volume"].tolist() == [200000]


def test_invalid_adjust():
    with pytest.raises(ValueError):
        AkShareSource(client=FakeAk()).daily("000001", "2024-01-01", "2024-01-05", "bad")


def test_tushare_requires_token(monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="TUSHARE_TOKEN"):
        TushareSource(client=object())


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_fetch_daily_caches(tmp_path, fmt):
    fake = FakeAk()
    src = AkShareSource(client=fake)
    kwargs = dict(start="2024-01-01", end="2024-01-05", source=src, fmt=fmt, data_dir=tmp_path)
    first = fetch_daily("000001", **kwargs)
    second = fetch_daily("000001", **kwargs)
    assert len(fake.calls) == 1
    assert (tmp_path / "akshare" / "daily" / f"000001_20240101_20240105_qfq.{fmt}").exists()
    pd.testing.assert_frame_equal(first, second, check_dtype=False)

    fetch_daily("000001", refresh=True, **kwargs)
    assert len(fake.calls) == 2


def test_fetch_stock_list_preserves_leading_zeros(tmp_path):
    src = AkShareSource(client=FakeAk())
    fetch_stock_list(source=src, data_dir=tmp_path)
    cached = fetch_stock_list(source=src, data_dir=tmp_path)
    assert cached["symbol"].tolist() == ["000001", "600519"]


def test_cli_daily(tmp_path, monkeypatch, capsys):
    fake = FakeAk()
    monkeypatch.setattr("qa_data.fetcher.get_source", lambda name: AkShareSource(client=fake))
    code = cli.main(
        ["daily", "000001", "--start", "2024-01-01", "--end", "2024-01-05",
         "--format", "csv", "--data-dir", str(tmp_path)]
    )
    assert code == 0
    assert "000001: 2 rows" in capsys.readouterr().out
    assert (tmp_path / "akshare" / "daily" / "000001_20240101_20240105_qfq.csv").exists()
