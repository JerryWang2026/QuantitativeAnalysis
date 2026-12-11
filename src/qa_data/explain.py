"""Plain-Chinese interpretation of backtest results for beginners."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from qa_data.backtest import BASELINE
from qa_data.strategies import TEMPLATES, Strategy, buy_and_hold

_KIND_OF = {t.fn: k for k, t in TEMPLATES.items()}


def _g(x: float) -> str:
    return f"{x:g}"


_PLAIN = {
    "ma_cross": lambda p: (f"{p['fast']} 日均线在 {p['slow']} 日均线上方时持有，跌到下方就卖出。"
                           "属于「追趋势」：涨势形成后才上车，跌势出现后才下车。"),
    "macd": lambda p: ("MACD 的快线 DIF 在慢线 DEA 上方（金叉后）持有，跌到下方（死叉）卖出。"
                       f"参数 ({p['fast']},{p['slow']},{p['signal']})。属于「追趋势」。"),
    "rsi": lambda p: (f"{p['window']} 日 RSI 跌到 {_g(p['low'])} 以下（跌得很猛、可能超卖）时买入，"
                      f"反弹到 {_g(p['high'])} 以上卖出。属于「抄底等反弹」，大部分时间空仓。"),
    "macd_rsi": lambda p: (f"MACD 金叉多头时持有，但如果 {p['rsi_window']} 日 RSI 已高于 {_g(p['rsi_max'])}"
                           "（涨得太热）就不持有。是「追趋势 + 防追高」。"),
    "ma_macd": lambda p: (f"股价在 {p['trend']} 日均线上方、并且 MACD 金叉多头时才持有，两个条件都要满足。"
                          "是更保守的「追趋势」。"),
    "ma_rsi_pullback": lambda p: (f"股价在 {p['trend']} 日均线上方（大方向向上）时，等 {p['rsi_window']} 日 RSI "
                                  f"回落到 {_g(p['low'])} 以下再买（买回调）；RSI 高于 {_g(p['high'])} 或跌破均线就卖。"),
    "boll": lambda p: (f"股价跌破布林带下轨（{p['window']} 日均线下方 {_g(p['k'])} 倍标准差，属于异常偏低）时买入，"
                       "回到中轨（均线）就卖出。属于「抄底等回归」。"),
}


def explain_strategy(s: Strategy) -> str:
    """One plain-Chinese sentence describing a rule's buy/sell logic."""
    if s.name == BASELINE or s.fn is buy_and_hold:
        return "第一天买入、一直拿着不动。用来当「及格线」：策略要比它好才有意义。"
    kind = _KIND_OF.get(s.fn)
    if kind is None:
        return s.description
    return _PLAIN[kind]({**TEMPLATES[kind].defaults, **s.params})


# (label, meaning, which direction is good)
METRIC_GUIDE: list[tuple[str, str, str]] = [
    ("总收益", "整段时间一共赚/亏了多少。", "越高越好"),
    ("年化收益", "把总收益折算成「平均每年」赚多少，便于不同时长比较。", "越高越好"),
    ("最大回撤", "从最高点跌到之后最低点的最大跌幅，代表「最难受时亏了多少」。显示为负数。",
     "越接近 0 越好（-10% 比 -30% 好）"),
    ("胜率", "所有买卖中赚钱的笔数占比。胜率高不代表赚得多：可能小赚很多次、大亏一次。", "越高越好，但要结合收益看"),
    ("夏普比率", "每承担一份波动风险能换来多少收益，综合衡量「赚得稳不稳」。", "越高越好；>1 算不错，<0 说明不如不做"),
    ("交易次数", "回测期间一共完成了多少笔买卖。", "太少（如个位数）时结论靠不住；太多则手续费吃掉收益"),
    ("样本内 / 样本外", "把历史分成前后两段：前段（样本内）用来挑出最好的规则，后段（样本外）检验它在「没见过的数据」上还灵不灵。",
     "样本外表现才更接近真实效果"),
]

EQUITY_GUIDE: list[str] = [
    "每条线代表一个策略的「净值」：起点是 1，涨到 1.2 表示赚了 20%，跌到 0.9 表示亏了 10%。",
    "黑色虚线是「一直持有」，是及格线；在它上方的策略那段时间比持有赚得多。",
    "竖直点线右边是「样本外」：规则是用左边的数据挑出来的，右边才是检验，重点看右边谁跑得好。",
    "线走得平、几乎不动的时候，说明策略在空仓（没持股），既不赚也不亏。",
    "线越平滑、向下的坑越浅，说明越稳；陡峭的大坑就是回撤。",
]

DISCLAIMER = ("回测只是用历史数据做的模拟，没有考虑 T+1、涨跌停、停牌、滑点等真实交易限制，"
              "过去有效不代表未来有效。以上解读仅供学习，不构成任何投资建议。")


@dataclass
class Interpretation:
    verdict: str  # one-line takeaway
    tone: str  # "good" | "mixed" | "bad"
    points: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)


def _pct(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}%"


def _num(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def interpret_backtest(ranked: pd.DataFrame, best: str, n_stocks: int) -> Interpretation:
    """Turn a ranked backtest table (from :func:`qa_data.backtest.rank`) into plain-Chinese findings."""
    idx = ranked.set_index("strategy")
    subject = f"这 {n_stocks} 只股票（等权组合）" if n_stocks > 1 else "这只股票"
    has_oos = "oos_sharpe" in idx.columns
    pre = "in_sample_" if has_oos else ""
    b, base = idx.loc[best], idx.loc[BASELINE] if BASELINE in idx.index else None
    points, cautions = [], []

    def g(row, col):
        return row.get(col, float("nan")) if row is not None else float("nan")

    is_label = "前段（样本内）" if has_oos else "整段时间"
    points.append(
        f"在{is_label}，表现最好的规则是 **{best}**：年化 {_pct(g(b, pre + 'annual_return'))}，"
        f"夏普 {_num(g(b, pre + 'sharpe'))}，最大回撤 {_pct(g(b, pre + 'max_drawdown'))}，"
        f"共交易 {int(g(b, pre + 'trades') or 0)} 次。"
        + (f"同期一直持有：年化 {_pct(g(base, pre + 'annual_return'))}，夏普 {_num(g(base, pre + 'sharpe'))}，"
           f"最大回撤 {_pct(g(base, pre + 'max_drawdown'))}。" if base is not None else ""))

    beat_sharpe = beat_return = None
    if has_oos and base is not None:
        bs, hs = g(b, "oos_sharpe"), g(base, "oos_sharpe")
        ba, ha = g(b, "oos_annual_return"), g(base, "oos_annual_return")
        bd, hd = g(b, "oos_max_drawdown"), g(base, "oos_max_drawdown")
        beat_sharpe = not _nan(bs) and not _nan(hs) and bs > hs
        beat_return = not _nan(ba) and not _nan(ha) and ba > ha
        points.append(
            f"拿到后段（样本外、规则没「见过」的数据）检验：{best} 年化 {_pct(ba)}、夏普 {_num(bs)}、回撤 {_pct(bd)}；"
            f"一直持有年化 {_pct(ha)}、夏普 {_num(hs)}、回撤 {_pct(hd)}。")
        if beat_sharpe and beat_return:
            points.append(f"结果：{best} 在样本外**收益和稳健度都跑赢了一直持有**。")
        elif beat_sharpe:
            points.append(f"结果：{best} 在样本外**更稳（夏普更高）但赚得更少**，相当于用少赚换来少跌。")
        elif beat_return:
            points.append(f"结果：{best} 在样本外**赚得更多但波动更大**，风险调整后不如一直持有。")
        else:
            points.append(f"结果：{best} 在样本外**没有跑赢一直持有**。")
        others = idx.drop(index=[BASELINE], errors="ignore")["oos_sharpe"]
        n_beat = int((others > hs).sum()) if not _nan(hs) else 0
        points.append(f"所有 {len(others)} 条规则中，有 {n_beat} 条在样本外夏普高于一直持有。")

        is_s = g(b, "in_sample_sharpe")
        if not _nan(is_s) and not _nan(bs) and is_s > 0 and (bs < 0 or bs < is_s * 0.5):
            cautions.append(f"**可能过拟合**：{best} 的夏普从样本内 {_num(is_s)} 掉到样本外 {_num(bs)}。"
                            "它在前段排第一，很可能只是碰巧适合那段行情，而不是真的有规律。")
        elif not beat_sharpe:
            cautions.append("样本内第一名在样本外没能跑赢基准，这是过拟合的典型信号：挑出来的规则不一定在未来有效。")

    trades = g(b, pre + "trades")
    if not _nan(trades) and trades < 10:
        cautions.append(f"{best} 只交易了 {int(trades)} 次，样本太少，胜率和收益可能是运气，参考价值有限。")
    expo = g(b, pre + "exposure")
    if not _nan(expo) and expo < 0.3:
        cautions.append(f"{best} 只有约 {expo * 100:.0f}% 的时间持股，大部分时间空仓：遇到大涨行情它往往踏空，"
                        "所以回撤小、收益也低。")
    if n_stocks < 5:
        cautions.append("只用了很少的股票，结论只代表这几只股票的这段历史，不能推广。")

    if has_oos and base is not None:
        if beat_sharpe and beat_return:
            tone = "good"
            verdict = (f"在{subject}的这段历史上，{best} 前后两段都比一直持有好，算是有一定效果；"
                       "但仍只是一次历史检验，建议换更多股票、更长时间再验证。")
        elif beat_sharpe or beat_return:
            tone = "mixed"
            verdict = (f"在{subject}上，{best} 只在部分指标上胜过一直持有，优势不明显；"
                       "是否值得用，取决于你更在意少跌还是多赚。")
        else:
            tone = "bad"
            verdict = (f"在{subject}上，这些技术规则没有表现出明显优势，"
                       "简单地一直持有反而更好。前段的「第一名」很可能是过拟合。")
    else:
        tone = "mixed"
        verdict = f"{best} 在整段时间排名第一，但没有样本外检验，无法判断它是否只是碰巧适合这段行情。"
    return Interpretation(verdict, tone, points, cautions)
