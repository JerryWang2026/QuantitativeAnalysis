"""Single-stock technical analysis report (Chinese Markdown + PNG charts).

Usage:
    python scripts/analyze_stock.py 600519 --years 3 --out reports

Requires the ``report`` extra: pip install -e '.[report]'
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qa_data import indicators as ind  # noqa: E402
from qa_data.backtest import BASELINE, backtest, rank, run_stock  # noqa: E402
from qa_data.fetcher import fetch_daily, fetch_stock_list  # noqa: E402
from qa_data.funds import fund_holders, recommend_funds  # noqa: E402
from qa_data.screener import _run_length  # noqa: E402
from qa_data.sources import get_source  # noqa: E402
from qa_data.strategies import STRATEGIES  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC",
                                   "Arial Unicode MS", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DISCLAIMER = (
    "> ⚠️ **风险提示**：本报告由程序基于公开历史行情与基金定期报告自动生成，仅用于研究与学习，"
    "**不构成任何投资建议**。技术指标与回测结果均基于历史数据，存在过拟合、幸存者偏差、"
    "未计入 T+1/涨跌停/停牌/滑点等局限，过去表现不代表未来收益。投资有风险，决策需谨慎。"
)


def pct(x: float, digits: int = 1) -> str:
    return "—" if pd.isna(x) else f"{x * 100:.{digits}f}%"


def num(x: float, digits: int = 2) -> str:
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "&#124;") for c in cols) + " |")
    return "\n".join(lines)


def last_cross(a: pd.Series, b: pd.Series) -> tuple[pd.Timestamp | None, str]:
    above = (a > b)[a.notna() & b.notna()]
    changes = above[above != above.shift()].iloc[1:]
    if changes.empty:
        return None, ""
    return changes.index[-1], "金叉" if changes.iloc[-1] else "死叉"


def drawdown(close: pd.Series) -> pd.Series:
    return close / close.cummax() - 1


# ---------------------------------------------------------------- charts
def chart_price(df: pd.DataFrame, path: Path, title: str) -> None:
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(df.index, df["close"], color="black", lw=1.2, label="收盘价")
    for w, c in [(20, "tab:orange"), (60, "tab:blue"), (120, "tab:green"), (250, "tab:red")]:
        ax.plot(df.index, df[f"ma{w}"], lw=1, color=c, label=f"MA{w}")
    ax.set_title(f"{title} 收盘价与均线（前复权）")
    ax.legend(loc="upper left", ncol=5, fontsize=9)
    ax.grid(alpha=0.3)
    axv.bar(df.index, df["volume"] / 1e4, color="gray", width=1.0)
    axv.set_ylabel("成交量(万股)")
    axv.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_macd(df: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    colors = np.where(df["hist"] >= 0, "tab:red", "tab:green")  # A-share: red up, green down
    ax.bar(df.index, df["hist"], color=colors, width=1.0, label="MACD 柱 (2×(DIF−DEA))")
    ax.plot(df.index, df["dif"], color="black", lw=1, label="DIF")
    ax.plot(df.index, df["dea"], color="tab:orange", lw=1, label="DEA")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title(f"{title} MACD(12,26,9)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_rsi(df: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(df.index, df["rsi6"], color="tab:gray", lw=0.8, alpha=0.8, label="RSI6")
    ax.plot(df.index, df["rsi14"], color="tab:purple", lw=1.2, label="RSI14")
    for y, c in [(70, "tab:red"), (30, "tab:green")]:
        ax.axhline(y, color=c, ls="--", lw=0.8)
    ax.set_ylim(0, 100)
    ax.set_title(f"{title} RSI（70 超买 / 30 超卖）")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_equity(curves: dict[str, pd.Series], split_at: pd.Timestamp | None, path: Path,
                 title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, eq in curves.items():
        style = {"color": "black", "lw": 2.0} if name == BASELINE else {"lw": 1.2}
        ax.plot(eq.index, eq, label=name, **style)
    if split_at is not None:
        ax.axvline(split_at, color="gray", ls="--", lw=1)
        ax.text(split_at, ax.get_ylim()[1], " 样本外 →", va="top", fontsize=9, color="gray")
    ax.axhline(1, color="gray", lw=0.6)
    ax.set_title(f"{title} 策略净值曲线（含 0.1% 单边成本）")
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- analysis
def screening_rule(reports_dir: Path) -> str | None:
    """Best rule from the latest multi-stock sample backtest, if available."""
    path = reports_dir / "sample_screen_backtest.csv"
    if not path.exists():
        return None
    ranked = pd.read_csv(path)
    ranked = ranked[ranked["strategy"] != BASELINE].sort_values("rank")
    return str(ranked.iloc[0]["strategy"]) if len(ranked) else None


def analyze(symbol: str, years: int, out: Path, cost: float, split: float) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp(date.today())
    eval_start = today - pd.DateOffset(years=years)
    fetch_start = eval_start - pd.DateOffset(days=450)  # warm-up for MA250 etc.
    src = get_source("akshare")

    name = symbol
    try:
        sl = fetch_stock_list(source=src)
        name = dict(zip(sl["symbol"].astype(str).str.zfill(6), sl["name"])).get(symbol, symbol)
    except Exception as exc:
        logging.warning("stock list unavailable: %s", exc)
    title = f"{name}({symbol})"

    raw = fetch_daily(symbol, start=fetch_start.date().isoformat(), end=today.date().isoformat(),
                      source=src)
    raw["date"] = pd.to_datetime(raw["date"])
    full = raw.set_index("date").sort_index()
    close = full["close"]
    for w in (5, 10, 20, 60, 120, 250):
        full[f"ma{w}"] = ind.sma(close, w)
    full = full.join(ind.macd(close))
    full["rsi6"], full["rsi14"] = ind.rsi(close, 6), ind.rsi(close, 14)
    view = full[full.index >= eval_start]
    last = full.iloc[-1]
    asof = full.index[-1].date()

    # --- overview
    ret_total = view["close"].iloc[-1] / view["close"].iloc[0] - 1
    n_days = len(view)
    ret_annual = (1 + ret_total) ** (252 / n_days) - 1
    vol = view["close"].pct_change().std() * np.sqrt(252)
    dd = drawdown(view["close"])
    mdd, mdd_date = dd.min(), dd.idxmin().date()
    y1 = full[full.index >= today - pd.DateOffset(years=1)]["close"]
    hi52, lo52 = y1.max(), y1.min()

    def chg(n: int) -> float:
        return close.iloc[-1] / close.iloc[-1 - n] - 1

    # --- indicators narrative
    mas = {w: last[f"ma{w}"] for w in (5, 10, 20, 60, 120, 250)}
    above = [w for w, v in mas.items() if last["close"] > v]
    order = list(mas.values())
    if all(a > b for a, b in zip(order, order[1:])):
        arrangement = "均线呈**多头排列**（短期均线依次在长期均线上方）"
    elif all(a < b for a, b in zip(order, order[1:])):
        arrangement = "均线呈**空头排列**（短期均线依次在长期均线下方）"
    else:
        arrangement = "均线**交织**，未形成明确的多头或空头排列"
    arrangement_short = arrangement.split("（")[0].split("，")[0]
    ma60_slope = full["ma60"].iloc[-1] / full["ma60"].iloc[-21] - 1
    ma250_slope = full["ma250"].iloc[-1] / full["ma250"].iloc[-21] - 1

    cross_date, cross_kind = last_cross(full["dif"], full["dea"])
    zero_date, zero_kind = last_cross(full["dif"], pd.Series(0.0, index=full.index))
    hist_prev = full["hist"].iloc[-6]
    hist_trend = (f"较 5 日前（{num(hist_prev)}）"
                  + ("上升" if last["hist"] > hist_prev else "下降")
                  + ("，由负转正" if hist_prev < 0 <= last["hist"] else
                     "，由正转负" if hist_prev >= 0 > last["hist"] else ""))
    macd_bull = last["dif"] > last["dea"]
    macd_desc = (
        f"DIF={num(last['dif'])}，DEA={num(last['dea'])}，MACD 柱={num(last['hist'])}。"
        f"DIF 位于 DEA {'上方' if macd_bull else '下方'}"
        + (f"（最近一次{cross_kind}出现在 {cross_date.date()}）" if cross_date is not None else "")
        + f"，处于零轴{'上方' if last['dif'] > 0 else '下方'}"
        + (f"（最近一次{'上穿' if zero_kind == '金叉' else '下穿'}零轴在 {zero_date.date()}）"
           if zero_date is not None else "")
        + f"；MACD 柱{hist_trend}。"
    )
    r14 = last["rsi14"]
    rsi_zone = "超买区（>70）" if r14 > 70 else "超卖区（<30）" if r14 < 30 else (
        "偏强区（50–70）" if r14 >= 50 else "偏弱区（30–50）")
    rsi14_view = view["rsi14"]
    rsi_desc = (f"RSI14={num(r14, 1)}，处于{rsi_zone}；RSI6={num(last['rsi6'], 1)}。"
                f"近 {years} 年 RSI14 低于 30 的交易日占 {pct((rsi14_view < 30).mean())}，"
                f"高于 70 的占 {pct((rsi14_view > 70).mean())}。")

    # --- backtest on this stock
    results = backtest({symbol: raw}, cost=cost, split=split, eval_start=eval_start)
    ranked = rank(results, "sharpe")
    full_res = results[results["period"] == "full"].set_index("strategy")
    split_at = pd.Timestamp(results.loc[results["period"] == "out_of_sample", "start"].iloc[0])
    base = ranked.set_index("strategy").loc[BASELINE]
    cand = ranked[ranked["strategy"] != BASELINE]
    best = cand.iloc[0]
    best_name = best["strategy"]
    best_ok = best["oos_sharpe"] > base["oos_sharpe"]
    beat_oos = cand[cand["oos_sharpe"] > base["oos_sharpe"]]["strategy"].tolist()
    beat_full = [s for s in full_res.index if s != BASELINE
                 and full_res.at[s, "sharpe"] > full_res.at[BASELINE, "sharpe"]]

    bt_table = pd.DataFrame({
        "排名": ranked["rank"],
        "策略": ranked["strategy"],
        "样本内夏普": ranked["in_sample_sharpe"].map(num),
        "样本内年化": ranked["in_sample_annual_return"].map(pct),
        "样本内回撤": ranked["in_sample_max_drawdown"].map(pct),
        "样本外夏普": ranked["oos_sharpe"].map(num),
        "样本外年化": ranked["oos_annual_return"].map(pct),
        "样本外回撤": ranked["oos_max_drawdown"].map(pct),
        "全期总收益": ranked["strategy"].map(lambda s: pct(full_res.at[s, "total_return"])),
        "全期胜率": ranked["strategy"].map(lambda s: pct(full_res.at[s, "win_rate"], 0)),
        "交易次数": ranked["strategy"].map(lambda s: int(full_res.at[s, "trades"])),
        "持仓占比": ranked["strategy"].map(lambda s: pct(full_res.at[s, "exposure"], 0)),
    })
    ranked.to_csv(out / f"{symbol}_backtest.csv", index=False, float_format="%.4f")

    curves = {}
    for s in [BASELINE] + cand["strategy"].head(4).tolist():
        r = run_stock(raw, STRATEGIES[s], cost).returns
        curves[s] = (1 + r[r.index >= eval_start]).cumprod()

    # --- current signals
    sig_rows = []
    ordered = raw.sort_values("date").reset_index(drop=True)
    for s in STRATEGIES.values():
        if s.name == BASELINE:
            continue
        sig = s.signal(ordered)
        on = bool(sig.iloc[-1])
        sig_rows.append({"策略": s.name, "规则": s.description,
                         "当前信号": "✅ 持有" if on else "⬜ 空仓",
                         "已持续(交易日)": _run_length(sig if on else ~sig)})
    signals = pd.DataFrame(sig_rows)
    sig_on = signals.set_index("策略")["当前信号"].str.startswith("✅")
    n_on = int(sig_on.sum())
    trend_rules = [n for n in sig_on.index if n.startswith("ma") and n != "ma60_rsi_pullback"]
    revert_rules = [n for n in sig_on.index if n not in trend_rules]
    n_trend_on, n_revert_on = int(sig_on[trend_rules].sum()), int(sig_on[revert_rules].sum())
    if n_trend_on > len(trend_rules) / 2 and n_revert_on == 0:
        style_note = "趋势跟随类规则多数给出持有，而均值回归类规则全部空仓：价格处于短期强势、但已明显偏离均值，追涨与等待回调两种思路分歧明显。"
    elif n_revert_on > 0 and n_trend_on <= len(trend_rules) / 2:
        style_note = "均值回归类规则给出持有、趋势类规则多数空仓：价格处于超跌后的观察区。"
    else:
        style_note = "各类规则信号不一致，没有明确共识。"
    rule = screening_rule(out)

    # --- funds
    funds_md, fund_stats = "基金持仓数据获取失败。", ""
    try:
        holders = fund_holders(symbol)
        fund_top = recommend_funds([symbol], top=15)
        latest_rep = holders["report_date"].max()
        n_latest = int((holders["report_date"] == latest_rep).sum())
        n_etf = int(holders["fund_name"].str.contains("ETF", case=False).sum())
        fund_stats = (f"数据源（新浪财经·基金持股）共列出 **{len(holders)}** 只基金（含 A/C 等不同份额）持有{name}，"
                      f"其中名称含 ETF 的 {n_etf} 只；最新报告期为 {latest_rep.date()}（{n_latest} 条）。"
                      f"按占基金净值比例排序（同一基金的不同份额已合并），前 {len(fund_top)} 只如下：")
        funds_md = md_table(pd.DataFrame({
            "基金代码": fund_top["fund_code"],
            "基金名称": fund_top["fund_name"],
            "全部份额代码": fund_top["share_class_codes"],
            "ETF": fund_top["is_etf"].map({True: "是", False: ""}),
            "占净值比例": fund_top["total_weight_pct"].map(lambda x: f"{x:.2f}%"),
            "报告期": fund_top["latest_report"].dt.date,
        }))
        holders.to_csv(out / f"{symbol}_fund_holders.csv", index=False)
    except Exception as exc:
        logging.warning("fund holders unavailable: %s", exc)

    # --- charts
    imgs = {k: f"{symbol}_{k}.png" for k in ("price_ma", "macd", "rsi", "equity")}
    chart_price(view, out / imgs["price_ma"], title)
    chart_macd(view, out / imgs["macd"], title)
    chart_rsi(view, out / imgs["rsi"], title)
    chart_equity(curves, split_at, out / imgs["equity"], title)

    # --- markdown
    ma_table = md_table(pd.DataFrame({
        "均线": [f"MA{w}" for w in mas],
        "数值": [num(v) for v in mas.values()],
        "收盘价相对均线": [pct(last["close"] / v - 1) for v in mas.values()],
    }))
    rule_line = "（未找到多股票样本回测结果，跳过）"
    rule_passed = None
    if rule:
        rule_passed = bool(sig_on.get(rule, False))
        rule_line = (f"最近一次多股票样本回测（[sample_screen_backtest.csv](sample_screen_backtest.csv)，"
                     f"39 只随机沪深股票）选出的规则是 **{rule}**（{STRATEGIES[rule].description}）。"
                     f"{name}当前 **{'通过' if rule_passed else '未通过'}** 该规则"
                     f"（{'处于持有信号' if rule_passed else '不在持有信号中'}）。"
                     f"注意：该规则在那次样本外检验中并未跑赢买入持有，可信度有限。")
    rule_concl = "" if rule is None else f"；{'通过' if rule_passed else '未通过'}多股票样本选出的 {rule} 规则"

    md = f"""# {title} 技术面分析报告

数据截至 **{asof}**｜分析区间：近 {years} 年（{view.index[0].date()} – {asof}）｜数据源：AkShare（新浪/东方财富），前复权日线｜生成工具：`scripts/analyze_stock.py`

{DISCLAIMER}

## 1. 行情概览

| 指标 | 数值 |
|---|---|
| 最新收盘价（前复权） | {num(last['close'])} |
| 近 20 / 60 / 250 个交易日涨跌 | {pct(chg(20))} / {pct(chg(60))} / {pct(chg(250))} |
| 近 {years} 年累计涨跌（年化） | {pct(ret_total)}（{pct(ret_annual)}） |
| 年化波动率 | {pct(vol)} |
| 近 {years} 年最大回撤 | {pct(mdd)}（最低点 {mdd_date}） |
| 52 周最高 / 最低 | {num(hi52)} / {num(lo52)} |
| 距 52 周高点 / 低点 | {pct(last['close'] / hi52 - 1)} / {pct(last['close'] / lo52 - 1)} |

![收盘价与均线]({imgs['price_ma']})

## 2. 技术指标现状

### 2.1 均线（MA）

{ma_table}

- {arrangement}；收盘价站上了 {len(above)}/6 条均线（{', '.join(f'MA{w}' for w in above) or '无'}）。
- 收盘价位于 MA250（年线）{'上方' if last['close'] > mas[250] else '下方'}，偏离 {pct(last['close'] / mas[250] - 1)}；位于 MA60 {'上方' if last['close'] > mas[60] else '下方'}，偏离 {pct(last['close'] / mas[60] - 1)}。
- MA60 近一个月变化 {pct(ma60_slope)}，MA250 近一个月变化 {pct(ma250_slope)}：中期趋势{'向上' if ma60_slope > 0 else '向下'}，长期趋势{'向上' if ma250_slope > 0 else '向下'}。

### 2.2 MACD

{macd_desc}

![MACD]({imgs['macd']})

### 2.3 RSI

{rsi_desc}

![RSI]({imgs['rsi']})

### 2.4 小结

- **趋势**：{arrangement_short}，长期趋势{'向上' if ma250_slope > 0 else '向下'}，价格{'高于' if last['close'] > mas[250] else '低于'}年线。
- **动能**：MACD {'多头' if macd_bull else '空头'}（DIF {'>' if macd_bull else '<'} DEA），DIF 在零轴{'上方' if last['dif'] > 0 else '下方'}，MACD 柱{hist_trend}。
- **强弱**：RSI14 {num(r14, 1)}，处于{rsi_zone}。

## 3. 单股策略回测

方法：只用{name}一只股票。近 {years} 年中前 {int(split * 100)}% 的交易日为**样本内**（用于排名），其余为**样本外**（{split_at.date()} 起，用于检验）。
收盘出信号、次日持仓，只做多，单边成本 {cost:.1%}。指标使用区间前约 450 天的历史预热，预热期不计入业绩。各规则定义见第 4 节表格。

{md_table(bt_table)}

- 样本内夏普最高的规则是 **{best_name}**（{STRATEGIES[best_name].description}）：样本内夏普 {num(best['in_sample_sharpe'])}，样本外夏普 {num(best['oos_sharpe'])}；同期买入持有的样本外夏普为 {num(base['oos_sharpe'])}。{'该规则在样本外仍跑赢买入持有。' if best_ok else '该规则在样本外**没有**跑赢买入持有，说明样本内排名第一并不可靠（过拟合迹象）。'}
- 样本外夏普高于买入持有的规则：{', '.join(beat_oos) or '无'}（{len(beat_oos)}/{len(cand)} 条）。
- 全区间夏普高于买入持有的规则：{', '.join(beat_full) or '无'}（{len(beat_full)}/{len(cand)} 条）。
- 单只股票、约 {n_days} 个交易日、交易次数不多，这样的回测统计意义有限；从 {len(cand)} 条规则中挑出最好的一条，本身就带有很强的数据挖掘偏差。
- 下图为买入持有与样本内排名前 4 的规则在全区间的净值曲线（虚线右侧为样本外）。

![策略净值曲线]({imgs['equity']})

## 4. 是否通过当前选股规则

{rule_line}

当前 {len(signals)} 条候选规则中有 **{n_on}** 条给出持有信号：趋势类（均线/MACD）{n_trend_on}/{len(trend_rules)}，均值回归类（RSI/布林带）{n_revert_on}/{len(revert_rules)}。{style_note}

{md_table(signals)}

## 5. 持有该股的基金

{fund_stats}

{funds_md}

> 基金持仓来自基金定期报告，通常滞后 1–4 个月。“占净值比例”越高，说明该基金对{name}的暴露越大，但这不代表该基金适合任何特定投资者。

## 6. 结论

- **技术面**：{arrangement_short}；MACD {'多头' if macd_bull else '空头'}；RSI14 处于{rsi_zone}。
- **回测**：在{name}上，{len(beat_oos)}/{len(cand)} 条规则样本外跑赢买入持有；样本内最佳规则 {best_name} 在样本外{'仍然有效' if best_ok else '失效'}。
- **选股**：当前有 {n_on}/{len(signals)} 条规则给出持有信号{rule_concl}。{style_note}
- 以上均为对历史数据的机械统计，**不构成投资建议**。

相关文件：[回测明细 CSV]({symbol}_backtest.csv)、[基金持仓 CSV]({symbol}_fund_holders.csv)

{DISCLAIMER}
"""
    path = out / f"{symbol}_analysis.md"
    path.write_text(md, encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("symbol")
    p.add_argument("--years", type=int, default=3)
    p.add_argument("--out", default="reports")
    p.add_argument("--cost", type=float, default=0.001)
    p.add_argument("--split", type=float, default=0.7)
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    print(analyze(args.symbol, args.years, Path(args.out), args.cost, args.split))


if __name__ == "__main__":
    main()
