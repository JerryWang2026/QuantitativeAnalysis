import numpy as np
import pandas as pd
import pytest

from qa_data import cli, indicators as ind
from qa_data.backtest import backtest, best_strategy, metrics, rank, run_stock
from qa_data.funds import recommend_funds
from qa_data.screener import screen
from qa_data.strategies import STRATEGIES, Strategy, rsi_reversion
from qa_data.universe import eligible, sample_symbols


def frame(close, start="2022-01-03"):
    close = np.asarray(close, dtype=float)
    d = pd.bdate_range(start, periods=len(close))
    return pd.DataFrame({"date": d, "open": close, "high": close, "low": close,
                         "close": close, "volume": 1.0, "amount": 1.0})


def random_walk(n=400, seed=0, drift=0.0005):
    rng = np.random.default_rng(seed)
    return frame(10 * np.cumprod(1 + rng.normal(drift, 0.02, n)))


def test_rsi_extremes_and_range():
    up = pd.Series(np.arange(1, 50, dtype=float))
    assert ind.rsi(up).iloc[-1] == 100
    r = ind.rsi(random_walk()["close"]).dropna()
    assert r.between(0, 100).all()
    assert ind.rsi(up).iloc[:13].isna().all()


def test_macd_on_uptrend_is_positive():
    m = ind.macd(pd.Series(np.linspace(10, 20, 100)))
    assert m["dif"].iloc[-1] > 0 and m["hist"].notna().iloc[-1]


def test_rsi_reversion_is_stateful():
    # Fall (RSI low -> enter), then rise (RSI high -> exit).
    close = pd.Series(list(np.linspace(20, 10, 30)) + list(np.linspace(10, 20, 30)))
    sig = rsi_reversion(close, window=6, low=20, high=80)
    assert sig.iloc[25] and not sig.iloc[-1]


def test_run_stock_trades_next_bar_with_costs():
    df = frame([10, 10, 11, 12, 12])
    always = Strategy("t", "", lambda c: pd.Series([False, True, True, False, False], index=c.index))
    run = run_stock(df, always, cost=0.01)
    # Signal on day1 close -> hold day2 (+10%) and day3 (+9.09%), exit day4.
    expected = (1.1 - 0.01) * (12 / 11) * (1 - 0.01) - 1  # entry cost deducted from day return
    assert run.trades["return"].iloc[0] == pytest.approx(expected)
    assert run.exposure.tolist() == [0, 0, 1, 1, 0]


def test_metrics_drawdown_and_win_rate():
    m = metrics(pd.Series([0.1, -0.5, 0.2]), pd.Series([0.1, -0.2, 0.3, 0.0]))
    assert m["max_drawdown"] == pytest.approx(-0.5)
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["trades"] == 4


def test_backtest_rank_and_best_excludes_baseline():
    prices = {s: random_walk(seed=i) for i, s in enumerate(["000001", "600000", "000002"])}
    results = backtest(prices, split=0.7)
    assert set(results["period"]) == {"in_sample", "out_of_sample", "full"}
    assert set(results["strategy"]) == set(STRATEGIES)
    ranked = rank(results, "sharpe")
    assert ranked["in_sample_sharpe"].dropna().is_monotonic_decreasing
    assert "oos_sharpe" in ranked
    assert best_strategy(ranked) != "buy_and_hold"


def test_backtest_eval_start_excludes_warmup():
    prices = {"600000": random_walk(seed=5)}
    cut = prices["600000"]["date"].iloc[200]
    res = backtest(prices, [STRATEGIES["macd"]], split=0.5, eval_start=cut)
    periods = res.set_index("period")
    assert periods.loc["full", "start"] == cut
    assert periods.loc["in_sample", "start"] == cut
    assert periods.loc["out_of_sample", "start"] == prices["600000"]["date"].iloc[300]


def test_screen_picks_stocks_in_signal_and_skips_stale():
    up, down = frame(np.linspace(10, 20, 100)), frame(np.linspace(20, 10, 100))
    stale = frame(np.linspace(10, 20, 90))
    picks = screen({"600000": up, "000001": down, "000002": stale},
                   STRATEGIES["ma_cross_5_20"], {"600000": "浦发银行"})
    assert picks["symbol"].tolist() == ["600000"]
    assert picks.loc[0, "name"] == "浦发银行"
    assert not picks.loc[0, "fresh"]


class FakeFundAk:
    data = {
        "600000": [("基金A", "1", 3.0, "2024-06-30"), ("基金A", "1", 2.0, "2024-03-31"),
                   ("某某ETF", "510300", 1.0, "2024-06-30"),
                   ("成长混合A", "000100", 2.0, "2024-06-30"), ("成长混合C", "000101", 2.0, "2024-06-30")],
        "000001": [("基金A", "1", 1.5, "2024-06-30")],
    }

    def stock_fund_stock_holder(self, symbol):
        if symbol not in self.data:
            raise ConnectionError("boom")
        rows = self.data[symbol]
        return pd.DataFrame({"基金名称": [r[0] for r in rows], "基金代码": [r[1] for r in rows],
                             "持仓数量": 1, "占流通股比例": 0.1, "持股市值": 100,
                             "占净值比例": [r[2] for r in rows], "截止日期": [r[3] for r in rows]})


def test_recommend_funds_ranks_by_overlap_and_uses_latest_report():
    funds = recommend_funds(["600000", "000001", "999999"], client=FakeFundAk())
    top = funds.iloc[0]
    assert top["fund_code"] == "000001" and top["picks_held"] == 2
    assert top["total_weight_pct"] == pytest.approx(4.5)  # 3.0 (latest) + 1.5
    by_code = funds.set_index("fund_code")
    assert by_code.loc["510300", "is_etf"]
    assert "000101" not in by_code.index  # C class merged into A
    assert by_code.loc["000100", "share_class_codes"] == "000100,000101"


def test_universe_sampling_excludes_st_and_bj():
    sl = pd.DataFrame({"symbol": ["000001", "600000", "000004", "830799", "920402", "600001"],
                       "name": ["平安银行", "浦发银行", "*ST国华", "北交所股", "北交所新码", "退市股"]})
    assert eligible(sl)["symbol"].tolist() == ["000001", "600000"]
    assert sample_symbols(sl, 1, seed=1) == sample_symbols(sl, 1, seed=1)


def test_cli_screen_runs_backtest_and_writes_outputs(tmp_path, monkeypatch, capsys):
    prices = {"600000": frame(np.linspace(10, 20, 300)), "000001": random_walk(300, seed=3)}
    monkeypatch.setattr(cli, "resolve_universe", lambda *a: (list(prices), {}))
    monkeypatch.setattr(cli, "load_prices", lambda *a, **k: prices)
    monkeypatch.setattr(cli, "recommend_funds", lambda syms, **k: pd.DataFrame({"fund_code": ["1"]}))
    out = tmp_path / "screen.csv"
    assert cli.main(["screen", "--funds", "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Best rule" in text and "NOT investment advice" in text
    assert out.exists() and (tmp_path / "screen_funds.csv").exists()


def test_make_strategy_custom_params_and_validation():
    from qa_data.strategies import make_strategy

    s = make_strategy("ma_cross", fast=3, slow=8)
    assert s.name == "ma_cross_3_8" and s.params == {"fast": 3, "slow": 8}
    with pytest.raises(ValueError):
        make_strategy("ma_cross", fast=20, slow=5)
    with pytest.raises(ValueError):
        make_strategy("rsi", bogus=1)


def test_equity_curves_baseline_matches_price():
    from qa_data.backtest import equity_curves

    df = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=5), "close": [10, 11, 12, 11, 13.0]})
    curves = equity_curves({"000001": df}, [STRATEGIES["buy_and_hold"]], cost=0.0)
    assert curves["buy_and_hold"].iloc[-1] == pytest.approx(1.3)
