import math

import pandas as pd
import pytest

from qa_data.explain import DISCLAIMER, interpret_backtest, explain_strategy
from qa_data.strategies import STRATEGIES, TEMPLATES, make_strategy

NAN = math.nan


def _ranked(best_oos_sharpe, best_oos_ret, best_trades=30, split=True):
    rows = [
        {"strategy": "rsi_20_60", "sharpe": 1.5, "annual_return": 0.25, "max_drawdown": -0.1,
         "trades": best_trades, "exposure": 0.6, "oos_sharpe": best_oos_sharpe,
         "oos_annual_return": best_oos_ret, "oos_max_drawdown": -0.08},
        {"strategy": "macd", "sharpe": 0.3, "annual_return": 0.05, "max_drawdown": -0.2,
         "trades": 40, "exposure": 0.5, "oos_sharpe": 0.2, "oos_annual_return": 0.03, "oos_max_drawdown": -0.2},
        {"strategy": "buy_and_hold", "sharpe": 0.5, "annual_return": 0.1, "max_drawdown": -0.3,
         "trades": 1, "exposure": 1.0, "oos_sharpe": 0.8, "oos_annual_return": 0.12, "oos_max_drawdown": -0.25},
    ]
    df = pd.DataFrame(rows)
    if split:
        df = df.rename(columns={c: f"in_sample_{c}" for c in ["sharpe", "annual_return", "max_drawdown", "trades", "exposure"]})
    else:
        df = df.drop(columns=[c for c in df.columns if c.startswith("oos_")])
    return df


def test_winner_beats_baseline():
    it = interpret_backtest(_ranked(1.2, 0.2), "rsi_20_60", 30)
    assert it.tone == "good"
    assert any("跑赢了一直持有" in p for p in it.points)
    assert any("1 条在样本外夏普高于" in p for p in it.points)
    assert not any("过拟合" in c for c in it.cautions)


def test_winner_loses_flags_overfit():
    it = interpret_backtest(_ranked(-0.2, -0.05, best_trades=4), "rsi_20_60", 1)
    assert it.tone == "bad"
    assert "一直持有反而更好" in it.verdict and "这只股票" in it.verdict
    text = " ".join(it.cautions)
    assert "过拟合" in text and "只交易了 4 次" in text and "很少的股票" in text


def test_mixed_result():
    it = interpret_backtest(_ranked(1.0, 0.05), "rsi_20_60", 30)
    assert it.tone == "mixed" and any("赚得更少" in p for p in it.points)


def test_no_split():
    it = interpret_backtest(_ranked(NAN, NAN, split=False), "rsi_20_60", 10)
    assert "没有样本外检验" in it.verdict
    assert "整段时间" in it.points[0]


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_every_builtin_rule_explained(name):
    assert len(explain_strategy(STRATEGIES[name])) > 10


def test_custom_template_params_used():
    for kind in TEMPLATES:
        assert explain_strategy(make_strategy(kind))
    assert "25" in explain_strategy(make_strategy("rsi", low=25))
    assert "投资建议" in DISCLAIMER
