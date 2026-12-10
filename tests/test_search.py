import pandas as pd
import pytest

from qa_data import cli
from qa_data.search import (
    AmbiguousSymbol, SymbolNotFound, pick_unique, resolve_symbol, search_stocks, snapshot,
)

STOCKS = pd.DataFrame({
    "symbol": ["600519", "000001", "601318", "001359", "000002", "002590", "000858", "605208"],
    "name": ["贵州茅台", "平安银行", "中国平安", "平安电工", "万  科Ａ", "万安科技", "五 粮 液", "永茂泰"],
})


@pytest.mark.parametrize("query", ["贵州茅台", "茅台", "600519", "sh600519", "600519.SH", "gzmt",
                                   "GZMT", "guizhoumaotai", " 茅 台 "])
def test_resolves_moutai(query):
    assert resolve_symbol(query, STOCKS) == "600519"


@pytest.mark.parametrize("query, code", [
    ("万科", "000002"),       # full-width Ａ and spaces in the listed name
    ("万科A", "000002"),
    ("五粮液", "000858"),
    ("zgpa", "601318"),
    ("payh", "000001"),
])
def test_resolves_normalized_names(query, code):
    assert resolve_symbol(query, STOCKS) == code


def test_ambiguous_lists_candidates():
    with pytest.raises(AmbiguousSymbol) as exc:
        resolve_symbol("平安", STOCKS)
    assert set(exc.value.candidates["symbol"]) == {"000001", "601318", "001359"}
    # prefix matches rank above substring matches
    assert exc.value.candidates["symbol"].iloc[-1] == "601318"


def test_not_found_and_code_prefix():
    with pytest.raises(SymbolNotFound):
        resolve_symbol("不存在", STOCKS)
    cands = search_stocks("6005", STOCKS)
    assert cands["symbol"].tolist() == ["600519"]
    assert pick_unique(search_stocks("6", STOCKS)) is None


def test_snapshot_fields():
    close = pd.Series(range(1, 101), dtype=float)
    bars = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=100), "open": close,
                         "high": close, "low": close, "close": close, "volume": 1.0})
    snap = snapshot(bars)
    assert snap["close"] == 100 and snap["ma5"] == 98
    assert snap["change_pct"] == pytest.approx(100 / 99 - 1)
    assert snap["rsi14"] == pytest.approx(100)


def test_cli_search_unique_and_ambiguous(tmp_path, capsys):
    args = ["--source", "demo", "--data-dir", str(tmp_path)]
    assert cli.main(["search", "茅台", *args]) == 0
    out = capsys.readouterr().out
    assert "600519 贵州茅台" in out and "RSI14" in out and "MA20" in out
    assert cli.main(["search", "平安", *args]) == 0
    out = capsys.readouterr().out
    assert "matches for" in out and "000001" in out and "601318" in out


def test_cli_daily_accepts_name_and_rejects_ambiguous(tmp_path, capsys):
    args = ["--source", "demo", "--data-dir", str(tmp_path), "--start", "2024-01-01",
            "--end", "2024-01-10", "--no-save"]
    assert cli.main(["daily", "宁德时代", *args]) == 0
    assert "300750:" in capsys.readouterr().out
    assert cli.main(["daily", "平安", *args]) == 2
    assert "601318" in capsys.readouterr().err
