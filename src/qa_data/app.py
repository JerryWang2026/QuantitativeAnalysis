"""Streamlit web UI: ``qa-data ui`` or ``streamlit run src/qa_data/app.py``."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from qa_data import indicators as ind
from qa_data.explain import DISCLAIMER as EXPLAIN_DISCLAIMER, EQUITY_GUIDE, METRIC_GUIDE, explain_strategy, interpret_backtest
from qa_data.backtest import BASELINE, METRICS, backtest, best_strategy, equity_curves, rank
from qa_data.fetcher import fetch_daily, fetch_stock_list
from qa_data.funds import fund_holders, recommend_funds
from qa_data.screener import screen
from qa_data.sources import ADJUST_CHOICES, SOURCES
from qa_data.search import pick_unique, search_stocks
from qa_data.sources.base import normalize_symbol
from qa_data.strategies import STRATEGIES, TEMPLATES, Strategy, make_strategy
from qa_data.universe import sample_symbols

# Apple system palette. A-share convention: red = up, green = down.
BLUE, RED, GREEN, ORANGE, PURPLE, GRAY, TEAL, PINK, INDIGO, YELLOW = (
    "#0071e3", "#ff3b30", "#34c759", "#ff9500", "#af52de", "#8e8e93", "#30b0c7", "#ff2d55", "#5856d6", "#ffcc00")
PALETTE = [BLUE, ORANGE, PURPLE, TEAL, PINK, INDIGO, GREEN, YELLOW, RED, "#a2845e", "#64d2ff", "#bf5af2"]
FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "PingFang SC", "Helvetica Neue", sans-serif'

CSS = f"""
<style>
html, body, [class*="css"], .stApp, button, input, textarea, select {{ font-family: {FONT} !important; }}
.stApp {{ background: #f5f5f7; color: #1d1d1f; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
header[data-testid="stHeader"] {{ background: rgba(245,245,247,0.72); backdrop-filter: saturate(180%) blur(20px); }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
section[data-testid="stSidebar"] {{ background: rgba(255,255,255,0.78); backdrop-filter: saturate(180%) blur(20px);
  border-right: 1px solid rgba(0,0,0,0.06); }}
h1, h2, h3 {{ letter-spacing: -0.02em; font-weight: 600 !important; color: #1d1d1f; }}
.hero h1 {{ font-size: 2.6rem; margin: 0; font-weight: 700 !important; }}
.hero p {{ color: #6e6e73; font-size: 1.1rem; margin: .25rem 0 1.2rem; }}
[data-testid="stTabs"] [role="tablist"] {{ background: rgba(118,118,128,0.12); border-radius: 10px; padding: 3px;
  gap: 2px; width: fit-content; border: none; }}
[data-testid="stTab"] {{ border-radius: 8px; padding: 6px 20px; color: #1d1d1f !important; transition: all .2s ease; }}
[data-testid="stTab"] p {{ font-size: .95rem; font-weight: 500; }}
[data-testid="stTab"][aria-selected="true"] {{ background: #fff; box-shadow: 0 3px 8px rgba(0,0,0,0.12), 0 3px 1px rgba(0,0,0,0.04); }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none; }}
[data-testid="stTabs"] hr {{ display: none; }}
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{ display: none; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ border-radius: 980px; padding: .45rem 1.3rem;
  font-weight: 500; border: none; transition: all .2s ease; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{ background: {BLUE}; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #0077ed; transform: scale(1.02); }}
.stButton > button[kind="secondary"] {{ background: rgba(0,113,227,0.08); color: {BLUE}; }}
[class*="st-key-card-"] {{ background: #fff; border-radius: 18px !important; border: none !important;
  box-shadow: 0 4px 24px rgba(0,0,0,0.06); padding: 1.1rem 1.2rem !important; }}
div[data-testid="stExpander"] {{ background: #fff; border-radius: 14px; border: none; box-shadow: 0 2px 12px rgba(0,0,0,0.05); }}
div[data-testid="stExpander"] details {{ border: none; }}
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea,
div[data-baseweb="select"] > div {{ border-radius: 10px !important; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; margin: .4rem 0 1rem; }}
.kpi {{ background: #fff; border-radius: 18px; padding: 16px 18px; box-shadow: 0 4px 24px rgba(0,0,0,0.06); }}
.kpi .label {{ color: #6e6e73; font-size: .82rem; }}
.kpi .value {{ font-size: 1.6rem; font-weight: 600; letter-spacing: -0.02em; margin-top: 2px; }}
.kpi .sub {{ font-size: .8rem; color: #86868b; margin-top: 2px; }}
.up {{ color: {RED}; }} .down {{ color: {GREEN}; }} .neutral {{ color: #1d1d1f; }}
.pill {{ display: inline-block; padding: 3px 12px; border-radius: 980px; font-size: .8rem; margin: 2px 4px 2px 0;
  background: rgba(0,113,227,0.08); color: {BLUE}; }}
.pill.red {{ background: rgba(255,59,48,0.1); color: {RED}; }} .pill.green {{ background: rgba(52,199,89,0.12); color: #248a3d; }}
.chart-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 2px 0 4px; }}
.chart-title {{ font-size: 1.15rem; font-weight: 600; letter-spacing: -0.01em; margin-right: 8px; }}
.chip {{ padding: 3px 12px; border-radius: 980px; font-size: .82rem; background: rgba(142,142,147,0.12); color: #3a3a3c; }}
.chip b {{ font-weight: 500; color: #6e6e73; margin-right: 4px; }}
.chip.up {{ background: rgba(255,59,48,0.1); color: {RED}; }} .chip.down {{ background: rgba(52,199,89,0.12); color: #248a3d; }}
.pill.gray {{ background: rgba(142,142,147,0.14); color: #6e6e73; }}
.note {{ color: #86868b; font-size: .82rem; line-height: 1.5; }}
.section-title {{ font-size: 1.35rem; font-weight: 600; letter-spacing: -0.015em; margin: 1.2rem 0 .4rem; }}
</style>
"""

PCT_COLS = ("annual_return", "total_return", "max_drawdown", "win_rate", "exposure", "ret_20d")
METRIC_LABELS = {"sharpe": "夏普比率", "annual_return": "年化收益", "total_return": "总收益",
                 "max_drawdown": "最大回撤", "win_rate": "胜率", "calmar": "卡玛比率"}
ADJUST_LABELS = {"qfq": "前复权", "hfq": "后复权", "none": "不复权"}
SOURCE_LABELS = {"akshare": "AkShare（实时，免费）", "tushare": "Tushare（需 TUSHARE_TOKEN）",
                 "demo": "示例数据（离线，非真实行情）"}
DISCLAIMER = ("回测基于历史数据和有限样本，最优规则是从多条候选中挑出来的，存在过拟合风险，未来未必有效；"
              "成本模型未考虑 T+1、涨跌停、停牌和滑点。仅供研究学习，不构成投资建议。")


# ---------- data ----------

@st.cache_data(show_spinner=False, ttl=3600)
def load_daily(symbol: str, start: str, end: str, adjust: str, source: str) -> pd.DataFrame:
    return fetch_daily(symbol, start=start, end=end, adjust=adjust, source=source)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_names(source: str) -> dict[str, str]:
    try:
        df = fetch_stock_list(source=source)
    except Exception:
        return {}
    return dict(zip(df["symbol"].astype(str).str.zfill(6), df["name"]))


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_stock_list(source: str) -> pd.DataFrame:
    return fetch_stock_list(source=source)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_holders(symbol: str) -> pd.DataFrame:
    return fund_holders(symbol)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_fund_recs(symbols: tuple[str, ...], top: int) -> pd.DataFrame:
    return recommend_funds(list(symbols), top=top, names=load_names("akshare"))


def load_many(symbols: list[str], cfg: dict, min_rows: int = 120) -> tuple[dict[str, pd.DataFrame], list[str]]:
    prices, failed = {}, []
    bar = st.progress(0.0, text="正在加载行情…")
    for i, sym in enumerate(symbols, 1):
        try:
            df = load_daily(sym, cfg["start"], cfg["end"], cfg["adjust"], cfg["source"])
            if len(df) >= min_rows:
                prices[sym] = df
            else:
                failed.append(f"{sym}（仅 {len(df)} 行）")
        except Exception as exc:  # keep going; report at the end
            failed.append(f"{sym}（{str(exc)[:60]}）")
        bar.progress(i / len(symbols), text=f"正在加载行情… {i}/{len(symbols)}  {sym}")
    bar.empty()
    return prices, failed


def find_stocks(query: str, source: str, limit: int = 20) -> pd.DataFrame:
    try:
        stocks = load_stock_list(source)
    except Exception:
        return pd.DataFrame(columns=["symbol", "name", "score", "match"])
    return search_stocks(query, stocks, limit=limit)


def parse_symbols(text: str, source: str = "akshare") -> tuple[list[str], list[str]]:
    """Split codes / names; names are resolved when there is one clear match."""
    good, bad = [], []
    for tok in text.replace("，", ",").replace("、", ",").replace(",", " ").split():
        try:
            code = normalize_symbol(tok)
        except ValueError:
            code = pick_unique(find_stocks(tok, source))
        if code is None:
            bad.append(tok)
        elif code not in good:
            good.append(code)
    return good, bad


# ---------- rules ----------

_KIND_OF = {t.fn: k for k, t in TEMPLATES.items()}


def preset_rules() -> list[dict]:
    rules = []
    for s in STRATEGIES.values():
        if s.name == BASELINE:
            continue
        kind = _KIND_OF[s.fn]
        rules.append({"name": s.name, "kind": kind, "params": {**TEMPLATES[kind].defaults, **s.params}})
    return rules


def to_strategy(rule: dict) -> Strategy:
    return make_strategy(rule["kind"], name=rule["name"], **rule["params"])


def rules_state() -> list[dict]:
    if "rules" not in st.session_state:
        st.session_state.rules = preset_rules()
    return st.session_state.rules


PARAM_LABELS = {"fast": "快线", "slow": "慢线", "signal": "信号线", "window": "周期", "low": "买入阈值",
                "high": "卖出阈值", "rsi_window": "RSI 周期", "rsi_max": "RSI 上限", "trend": "趋势均线", "k": "标准差倍数"}


def param_inputs(kind: str, key: str, values: dict | None = None) -> dict:
    defaults = {**TEMPLATES[kind].defaults, **(values or {})}
    cols = st.columns(len(defaults))
    out = {}
    for col, (p, v) in zip(cols, defaults.items()):
        with col:
            if isinstance(TEMPLATES[kind].defaults[p], float):
                out[p] = float(st.number_input(PARAM_LABELS.get(p, p), value=float(v), step=0.5 if p != "k" else 0.1,
                                               min_value=0.1, max_value=100.0, key=f"{key}_{p}"))
            else:
                out[p] = int(st.number_input(PARAM_LABELS.get(p, p), value=int(v), step=1, min_value=1,
                                             max_value=500, key=f"{key}_{p}"))
    return out


# ---------- formatting ----------

def fmt_pct(x, digits: int = 1) -> str:
    return "—" if x is None or pd.isna(x) else f"{x * 100:+.{digits}f}%"


def tone(x) -> str:
    if x is None or pd.isna(x) or x == 0:
        return "neutral"
    return "up" if x > 0 else "down"


def kpis(items: list[tuple[str, str, str, str]]) -> None:
    html = "".join(
        f'<div class="kpi"><div class="label">{label}</div><div class="value {cls}">{value}</div>'
        f'<div class="sub">{sub}</div></div>' for label, value, sub, cls in items)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def pretty_table(df: pd.DataFrame, pct_cols: tuple[str, ...] = PCT_COLS) -> pd.DataFrame:
    """Format numbers for display (percentages, 2 decimals, blank-safe NaN)."""
    out = df.copy()
    for c in out.columns:
        if any(c.endswith(p) for p in pct_cols):
            out[c] = out[c].map(lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
    return out


def style_fig(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_white", font=dict(family=FONT, color="#1d1d1f", size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(0,0,0,0.1)", tickformat="%Y-%m",
                     rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.06)", zeroline=False)
    return fig


def card(name: str):
    return st.container(border=True, key=f"card-{name}")


# ---------- sidebar ----------

def sidebar() -> dict:
    with st.sidebar:
        st.markdown("### 设置")
        source = st.selectbox("数据源", SOURCES, format_func=SOURCE_LABELS.get, key="source")
        adjust = st.selectbox("复权方式", ADJUST_CHOICES, format_func=ADJUST_LABELS.get, key="adjust")
        today = date.today()
        c1, c2 = st.columns(2)
        start = c1.date_input("开始日期", today - timedelta(days=365 * 4), max_value=today, key="start")
        end = c2.date_input("结束日期", today, max_value=today, key="end")
        years = st.slider("统计/回测区间（最近 N 年）", 1, 10, 3, key="years",
                          help="开始日期之后、区间之前的数据只用于指标预热，不计入收益")
        cost = st.number_input("单边交易成本（‰）", 0.0, 10.0, 1.0, 0.1, key="cost_permille") / 1000
        if source == "demo":
            st.info("示例数据为随机生成，仅用于体验界面，不代表真实行情。")
        st.markdown(f'<p class="note">{DISCLAIMER}</p>', unsafe_allow_html=True)
    if start >= end:
        st.error("开始日期必须早于结束日期")
        st.stop()
    eval_start = max(pd.Timestamp(start), pd.Timestamp(end) - pd.DateOffset(years=years))
    return {"source": source, "adjust": adjust, "start": start.isoformat(), "end": end.isoformat(),
            "eval_start": eval_start, "cost": cost}


# ---------- tab: single stock ----------

def resolve_stock_input(text: str, source: str, slot) -> str | None:
    """Code -> itself; name/pinyin -> unique match, or let the user pick from candidates."""
    if not text.strip():
        st.info("输入股票代码、名称或拼音首字母开始分析。")
        return None
    try:
        return normalize_symbol(text)
    except ValueError:
        pass
    cands = find_stocks(text, source)
    if cands.empty:
        st.warning(f"没有找到与「{text}」匹配的股票，试试代码、全称或拼音首字母。")
        return None
    sym = pick_unique(cands)
    if sym:
        return sym
    labels = [f"{s}  {n}" for s, n in zip(cands["symbol"], cands["name"])]
    choice = slot.selectbox(f"找到 {len(cands)} 只匹配的股票", labels, key=f"stock_pick_{text}")
    return choice.split()[0]


def chart_header(title: str, stats: list[tuple[str, str, str]]) -> None:
    """Chart title plus a row of small value chips: (label, value, tone)."""
    chips = "".join(f'<span class="chip {tone}"><b>{label}</b> {value}</span>' for label, value, tone in stats)
    st.markdown(f'<div class="chart-head"><span class="chart-title">{title}</span>{chips}</div>',
                unsafe_allow_html=True)


def macd_chart(view: pd.DataFrame, params: tuple[int, int, int]) -> None:
    last = view.iloc[-1]
    hist_tone = "up" if last["hist"] >= 0 else "down"
    with card("macd"):
        chart_header(f"MACD({params[0]},{params[1]},{params[2]})", [
            ("DIF", f"{last['dif']:.2f}", "neutral"), ("DEA", f"{last['dea']:.2f}", "neutral"),
            ("柱", f"{last['hist']:+.2f}", hist_tone),
            ("状态", "金叉多头" if last["dif"] > last["dea"] else "死叉空头", hist_tone)])
        pos = view["hist"].where(view["hist"] >= 0)
        neg = view["hist"].where(view["hist"] < 0)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=view["date"], y=pos, name="红柱", marker=dict(color=RED, line_width=0),
                             opacity=0.75, hovertemplate="%{y:.2f}"))
        fig.add_trace(go.Bar(x=view["date"], y=neg, name="绿柱", marker=dict(color=GREEN, line_width=0),
                             opacity=0.75, hovertemplate="%{y:.2f}"))
        fig.add_trace(go.Scatter(x=view["date"], y=view["dif"], name="DIF",
                                 line=dict(color=BLUE, width=2), hovertemplate="%{y:.2f}"))
        fig.add_trace(go.Scatter(x=view["date"], y=view["dea"], name="DEA",
                                 line=dict(color=ORANGE, width=2), hovertemplate="%{y:.2f}"))
        fig.add_hline(y=0, line=dict(color="rgba(0,0,0,0.25)", width=1))
        fig.update_layout(bargap=0, barmode="overlay")
        st.plotly_chart(style_fig(fig, 420), width="stretch")


def rsi_chart(view: pd.DataFrame, r1: int, r2: int, bands: tuple[int, int]) -> None:
    lo, hi = bands
    v1, v2 = view[f"RSI{r1}"].iloc[-1], view[f"RSI{r2}"].iloc[-1]
    state = "超买" if v2 >= hi else "超卖" if v2 <= lo else "中性"
    tone = "up" if state == "超买" else "down" if state == "超卖" else "neutral"
    with card("rsi"):
        chart_header("RSI", [(f"RSI{r1}", f"{v1:.1f}", "neutral"), (f"RSI{r2}", f"{v2:.1f}", tone),
                             ("状态", state, tone), ("区间", f"{lo} 超卖 / {hi} 超买", "neutral")])
        fig = go.Figure()
        fig.add_hrect(y0=hi, y1=100, fillcolor=RED, opacity=0.07, line_width=0)
        fig.add_hrect(y0=0, y1=lo, fillcolor=GREEN, opacity=0.07, line_width=0)
        for y, color, label in ((hi, RED, f"超买 {hi}"), (lo, GREEN, f"超卖 {lo}")):
            fig.add_hline(y=y, line=dict(color=color, width=1.2, dash="dash"), opacity=0.7,
                          annotation_text=label, annotation_position="top left",
                          annotation_font=dict(color=color, size=12), annotation_bgcolor="rgba(255,255,255,0.85)")
        fig.add_hline(y=50, line=dict(color="rgba(0,0,0,0.2)", width=1, dash="dot"))
        fig.add_trace(go.Scatter(x=view["date"], y=view[f"RSI{r1}"], name=f"RSI{r1}",
                                 line=dict(color="rgba(142,142,147,0.75)", width=1.2), hovertemplate="%{y:.1f}"))
        fig.add_trace(go.Scatter(x=view["date"], y=view[f"RSI{r2}"], name=f"RSI{r2}",
                                 line=dict(color=PURPLE, width=2.2), hovertemplate="%{y:.1f}"))
        fig.update_yaxes(range=[0, 100], tickvals=[0, lo, 50, hi, 100])
        st.plotly_chart(style_fig(fig, 380), width="stretch")


def tab_stock(cfg: dict) -> None:
    c1, c2 = st.columns([1, 3])
    symbol_in = c1.text_input("股票代码 / 名称 / 拼音", "600519", key="stock_symbol",
                              help="支持模糊搜索：600519、贵州茅台、茅台、gzmt、maotai")
    with c2.expander("指标参数", expanded=False):
        a, b, c = st.columns(3)
        ma_text = a.text_input("均线周期（逗号分隔）", "5, 10, 20, 60, 120, 250", key="ma_windows")
        boll_on = a.toggle("显示布林带", False, key="boll_on")
        bw = a.number_input("布林周期", 5, 120, 20, key="boll_w")
        bk = a.number_input("布林倍数", 0.5, 4.0, 2.0, 0.1, key="boll_k")
        mf = b.number_input("MACD 快线", 2, 60, 12, key="macd_fast")
        ms = b.number_input("MACD 慢线", 3, 120, 26, key="macd_slow")
        mg = b.number_input("MACD 信号线", 2, 60, 9, key="macd_signal")
        r1 = c.number_input("RSI 短周期", 2, 60, 6, key="rsi_short")
        r2 = c.number_input("RSI 长周期", 2, 60, 14, key="rsi_long")
        ob = c.slider("超卖 / 超买线", 0, 100, (30, 70), key="rsi_bands")

    symbol = resolve_stock_input(symbol_in, cfg["source"], c1)
    if symbol is None:
        return
    try:
        windows = sorted({int(w) for w in ma_text.replace("，", ",").split(",") if w.strip()})
    except ValueError:
        st.warning("均线周期请输入整数，用逗号分隔")
        return
    if mf >= ms:
        st.warning("MACD 快线必须小于慢线")
        return

    with st.spinner("加载行情…"):
        try:
            df = load_daily(symbol, cfg["start"], cfg["end"], cfg["adjust"], cfg["source"])
        except Exception as exc:
            st.error(f"获取 {symbol} 行情失败：{exc}")
            return
    if df.empty:
        st.warning("没有数据")
        return
    name = load_names(cfg["source"]).get(symbol, "")
    df = df.assign(date=pd.to_datetime(df["date"])).sort_values("date").reset_index(drop=True)
    close = df["close"].astype(float)
    for w in windows:
        df[f"MA{w}"] = ind.sma(close, w)
    m = ind.macd(close, mf, ms, mg)
    df[["dif", "dea", "hist"]] = m[["dif", "dea", "hist"]].to_numpy()
    df[f"RSI{r1}"], df[f"RSI{r2}"] = ind.rsi(close, r1), ind.rsi(close, r2)
    bb = ind.bollinger(close, int(bw), float(bk))
    view = df[df["date"] >= cfg["eval_start"]].reset_index(drop=True)
    if len(view) < 2:
        st.warning("区间内数据不足")
        return

    last, prev = view.iloc[-1], view.iloc[-2]
    vc = view["close"].astype(float)
    eq = vc / vc.iloc[0]
    mdd = float((eq / eq.cummax() - 1).min())
    hi52 = df[df["date"] >= last["date"] - pd.Timedelta(days=365)]["high"].max()
    rsi_v = last[f"RSI{r2}"]
    rsi_state = "超买" if rsi_v >= ob[1] else "超卖" if rsi_v <= ob[0] else "中性"
    macd_bull = last["dif"] > last["dea"]
    above = [w for w in windows if last["close"] > last[f"MA{w}"]]

    st.markdown(f'<div class="section-title">{name or symbol} <span class="note">{symbol} · '
                f'{last["date"]:%Y-%m-%d} · {ADJUST_LABELS[cfg["adjust"]]}</span></div>', unsafe_allow_html=True)
    day = last["close"] / prev["close"] - 1
    kpis([
        ("最新收盘", f"{last['close']:.2f}", f"日涨跌 {fmt_pct(day, 2)}", tone(day)),
        ("区间涨跌", fmt_pct(eq.iloc[-1] - 1), f"自 {view['date'].iloc[0]:%Y-%m-%d}", tone(eq.iloc[-1] - 1)),
        ("区间最大回撤", fmt_pct(mdd), "", "down" if mdd < 0 else "neutral"),
        ("距 52 周高点", fmt_pct(last["close"] / hi52 - 1), f"高点 {hi52:.2f}", "neutral"),
        (f"RSI{r2}", f"{rsi_v:.1f}", rsi_state, "up" if rsi_state == "超买" else "down" if rsi_state == "超卖" else "neutral"),
        ("MACD", "多头" if macd_bull else "空头", f"DIF {last['dif']:.2f} / DEA {last['dea']:.2f}",
         "up" if macd_bull else "down"),
    ])
    pills = "".join(f'<span class="pill {"red" if w in above else "green"}">{"站上" if w in above else "跌破"} MA{w}</span>'
                    for w in windows)
    st.markdown(pills, unsafe_allow_html=True)

    with card("candle"):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=view["date"], open=view["open"], high=view["high"], low=view["low"],
                                     close=view["close"], name="K线", increasing_line_color=RED,
                                     decreasing_line_color=GREEN, increasing_fillcolor=RED,
                                     decreasing_fillcolor=GREEN), 1, 1)
        for i, w in enumerate(windows):
            fig.add_trace(go.Scatter(x=view["date"], y=view[f"MA{w}"], name=f"MA{w}",
                                     line=dict(width=1.4, color=PALETTE[i % len(PALETTE)])), 1, 1)
        if boll_on:
            bv = bb[df["date"] >= cfg["eval_start"]].reset_index(drop=True)
            for col, dash in (("upper", "dot"), ("lower", "dot")):
                fig.add_trace(go.Scatter(x=view["date"], y=bv[col], name=f"布林{'上' if col == 'upper' else '下'}轨",
                                         line=dict(width=1, color=GRAY, dash=dash)), 1, 1)
        colors = np.where(view["close"] >= view["open"], RED, GREEN)
        fig.add_trace(go.Bar(x=view["date"], y=view["volume"], name="成交量", marker_color=colors,
                             opacity=0.55, showlegend=False), 2, 1)
        fig.update_layout(xaxis_rangeslider_visible=False)
        st.plotly_chart(style_fig(fig, 560), width="stretch")

    rsi_chart(view, r1, r2, ob)
    macd_chart(view, (mf, ms, mg))

    st.markdown('<div class="section-title">各规则在该股的表现</div>', unsafe_allow_html=True)
    rules = rules_state()
    split = st.slider("样本内比例", 0.5, 0.9, 0.7, 0.05, key="stock_split",
                      help="前面这部分用来排名，后面的部分作为样本外检验")
    strategies = [STRATEGIES[BASELINE], *[to_strategy(r) for r in rules]]
    res = backtest({symbol: df}, strategies, cost=cfg["cost"], split=split, eval_start=cfg["eval_start"])
    ranked = rank(res, "sharpe")
    signals = {s.name: bool(s.signal(df).iloc[-1]) for s in strategies}
    ranked.insert(2, "当前信号", ranked["strategy"].map(lambda n: "持有" if signals[n] else "空仓"))
    show_ranked(ranked, strategies)
    with card("stock-eq"):
        st.markdown("**策略净值**　<span class='note'>起点 = 1，虚线为买入持有</span>", unsafe_allow_html=True)
        curves = equity_curves({symbol: df}, strategies, cfg["cost"], cfg["eval_start"])
        st.plotly_chart(equity_fig(curves, res), width="stretch")


def show_ranked(ranked: pd.DataFrame, strategies: list[Strategy]) -> None:
    desc = {s.name: s.description for s in strategies} | {BASELINE: "基准：一直持有"}
    ranked = ranked.assign(说明=ranked["strategy"].map(desc))
    cols = [c for c in ["rank", "strategy", "说明", "当前信号", "in_sample_sharpe", "in_sample_annual_return",
                        "in_sample_max_drawdown", "in_sample_win_rate", "in_sample_trades", "oos_sharpe",
                        "oos_annual_return", "oos_max_drawdown", "oos_win_rate"] if c in ranked.columns]
    labels = {"rank": "排名", "strategy": "规则", "in_sample_sharpe": "样本内夏普", "in_sample_annual_return": "样本内年化",
              "in_sample_max_drawdown": "样本内回撤", "in_sample_win_rate": "样本内胜率", "in_sample_trades": "交易次数",
              "oos_sharpe": "样本外夏普", "oos_annual_return": "样本外年化", "oos_max_drawdown": "样本外回撤",
              "oos_win_rate": "样本外胜率"}
    t = ranked[cols]
    st.dataframe(pretty_table(t), height=36 * (len(t) + 1) + 3,
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.Column(labels.get(c, c)) for c in cols})


def equity_fig(curves: pd.DataFrame, res: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(curves.columns):
        base = col == BASELINE
        fig.add_trace(go.Scatter(x=curves.index, y=curves[col], name="买入持有" if base else col,
                                 line=dict(width=2.6 if base else 1.4,
                                           color="#1d1d1f" if base else PALETTE[i % len(PALETTE)],
                                           dash="dash" if base else "solid")))
    if (res["period"] == "out_of_sample").any():
        cut = res.loc[res["period"] == "out_of_sample", "start"].iloc[0]
        fig.add_vline(x=cut, line_dash="dot", line_color=GRAY)
        fig.add_annotation(x=cut, y=1, yref="paper", text="样本外 →", showarrow=False, xanchor="left",
                           font=dict(color=GRAY))
    return style_fig(fig, 460)


# ---------- tab: rules + backtest ----------

def tab_rules() -> None:
    rules = rules_state()
    st.markdown('<div class="section-title">规则库</div>', unsafe_allow_html=True)
    st.markdown('<p class="note">回测和选股都使用这里的规则。可以修改参数、删除，或新增自定义规则。</p>',
                unsafe_allow_html=True)
    with card("new-rule"):
        kind = st.selectbox("新增规则类型", list(TEMPLATES), format_func=lambda k: TEMPLATES[k].label, key="new_kind")
        params = param_inputs(kind, "new")
        c1, c2 = st.columns([3, 1])
        name = c1.text_input("名称（可选）", "", key="new_name", placeholder="留空自动命名")
        c2.write("")
        c2.write("")
        if c2.button("添加规则", type="primary", width="stretch", key="add_rule"):
            try:
                s = make_strategy(kind, name=name.strip() or None, **params)
                if any(r["name"] == s.name for r in rules):
                    st.warning(f"已存在同名规则 {s.name}")
                else:
                    rules.append({"name": s.name, "kind": kind, "params": s.params})
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    for i, r in enumerate(list(rules)):
        try:
            desc = to_strategy(r).description
        except ValueError as exc:
            desc = f"参数无效：{exc}"
        with st.expander(f"**{r['name']}** · {TEMPLATES[r['kind']].label} · {desc}"):
            new = param_inputs(r["kind"], f"rule_{r['name']}", r["params"])
            c1, c2, _ = st.columns([1, 1, 4])
            if c1.button("保存", key=f"save_{r['name']}", type="primary"):
                try:
                    make_strategy(r["kind"], name=r["name"], **new)
                    rules[i] = {**r, "params": new}
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            if c2.button("删除", key=f"del_{r['name']}"):
                rules.pop(i)
                st.rerun()
    c1, _ = st.columns([1, 4])
    if c1.button("恢复默认规则"):
        st.session_state.rules = preset_rules()
        st.rerun()


def universe_inputs(key: str, cfg: dict) -> tuple[list[str], dict[str, str]] | None:
    mode = st.radio("股票池", ["指定股票", "随机抽样"], horizontal=True, key=f"{key}_mode")
    names = load_names(cfg["source"])
    if mode == "指定股票":
        text = st.text_area("股票代码或名称（空格或逗号分隔）",
                            "600519 000858 600036 601318 000001 300750 002594 600900", key=f"{key}_symbols")
        syms, bad = parse_symbols(text, cfg["source"])
        if bad:
            st.warning("无法识别或匹配多只股票（请写全称或代码）：" + "、".join(bad))
        return syms, names
    c1, c2 = st.columns(2)
    n = c1.number_input("抽样数量", 5, 500, 30, key=f"{key}_n")
    seed = c2.number_input("随机种子", 0, 10_000, 42, key=f"{key}_seed")
    try:
        return sample_symbols(load_stock_list(cfg["source"]), int(n), int(seed)), names
    except Exception as exc:
        st.error(f"获取股票列表失败：{exc}")
        return None


def show_explain(ranked: pd.DataFrame, best: str, n: int, strategies: list) -> None:
    it = interpret_backtest(ranked, best, n)
    with card("bt-explain"):
        st.markdown("#### 💡 解读：这次回测说明了什么")
        {"good": st.success, "mixed": st.info, "bad": st.warning}[it.tone](it.verdict)
        st.markdown("\n".join(f"- {p}" for p in it.points))
        if it.cautions:
            st.markdown("**需要注意**")
            st.markdown("\n".join(f"- ⚠️ {c}" for c in it.cautions))
        with st.expander("📖 每条规则是什么意思"):
            st.markdown("\n".join(f"- **{s.name}**：{explain_strategy(s)}" for s in strategies))
        with st.expander("📊 指标怎么看（哪个高好、哪个低好）"):
            st.markdown("| 指标 | 含义 | 怎么看 |\n|---|---|---|\n"
                        + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in METRIC_GUIDE))
        st.caption(EXPLAIN_DISCLAIMER)


def tab_backtest(cfg: dict) -> None:
    rules = rules_state()
    with card("bt-form"):
        uni = universe_inputs("bt", cfg)
        c1, c2, c3 = st.columns(3)
        split = c1.slider("样本内比例", 0.5, 0.9, 0.7, 0.05, key="bt_split")
        metric = c2.selectbox("排名指标", METRICS, format_func=METRIC_LABELS.get, key="bt_metric")
        chosen = c3.multiselect("参与回测的规则", [r["name"] for r in rules],
                                default=[r["name"] for r in rules], key="bt_rules")
        run = st.button("开始回测", type="primary", key="bt_run")
    if run:
        if not uni or not uni[0]:
            st.warning("请先指定股票")
        elif not chosen:
            st.warning("请至少选择一条规则")
        else:
            prices, failed = load_many(uni[0], cfg)
            if failed:
                st.caption("未加载：" + "，".join(failed))
            if not prices:
                st.error("没有可用的行情数据")
            else:
                strategies = [STRATEGIES[BASELINE], *[to_strategy(r) for r in rules if r["name"] in chosen]]
                with st.spinner("回测中…"):
                    res = backtest(prices, strategies, cost=cfg["cost"], split=split, eval_start=cfg["eval_start"])
                    ranked = rank(res, metric)
                    curves = equity_curves(prices, strategies, cfg["cost"], cfg["eval_start"])
                st.session_state.bt = {"strategies": strategies, "res": res, "ranked": ranked, "curves": curves, "best": best_strategy(ranked),
                                       "n": len(prices), "metric": metric}
                st.session_state.sc_rule = st.session_state.bt["best"]
    bt = st.session_state.get("bt")
    if not bt:
        return
    ranked, best = bt["ranked"], bt["best"]
    idx = ranked.set_index("strategy")
    has_oos = "oos_sharpe" in idx.columns
    k = [("股票数", str(bt["n"]), "", "neutral"), ("样本内最优", best, METRIC_LABELS[bt["metric"]], "neutral")]
    if has_oos:
        b, base = idx.at[best, "oos_sharpe"], idx.at[BASELINE, "oos_sharpe"]
        k += [("最优规则样本外夏普", f"{b:.2f}", f"买入持有 {base:.2f}", "up" if b > base else "down"),
              ("样本外跑赢基准", f"{int((idx.drop(BASELINE)['oos_sharpe'] > base).sum())}/{len(idx) - 1}",
               "按夏普比较", "neutral")]
    kpis(k)
    if has_oos and not idx.at[best, "oos_sharpe"] > idx.at[BASELINE, "oos_sharpe"]:
        st.warning("样本内最优规则在样本外没有跑赢买入持有，可能是过拟合。")
    show_explain(ranked, best, bt["n"], bt["strategies"])
    show_ranked(ranked, bt["strategies"])
    with card("bt-eq"):
        st.markdown("**组合净值**　<span class='note'>等权组合，起点 = 1，虚线为买入持有</span>", unsafe_allow_html=True)
        st.plotly_chart(equity_fig(bt["curves"], bt["res"]), width="stretch", key="bt_equity")
        with st.expander("📈 净值曲线怎么看"):
            st.markdown("\n".join(f"- {t}" for t in EQUITY_GUIDE))
    st.download_button("下载回测结果 CSV", ranked.to_csv(index=False).encode("utf-8-sig"),
                       "backtest.csv", "text/csv")


# ---------- tab: screen ----------

def tab_screen(cfg: dict) -> None:
    rules = rules_state()
    names_list = [r["name"] for r in rules]
    best = st.session_state.get("bt", {}).get("best")
    with card("sc-form"):
        uni = universe_inputs("sc", cfg)
        c1, c2 = st.columns([2, 1])
        rule = c1.selectbox("选股规则", names_list, index=names_list.index(best) if best in names_list else 0,
                            key="sc_rule", help="默认使用最近一次回测的最优规则")
        fresh = c2.number_input("新信号天数", 1, 60, 5, key="sc_fresh", help="信号在 N 天内出现的标记为新信号")
        r = next(x for x in rules if x["name"] == rule)
        st.markdown(f'<span class="pill">{to_strategy(r).description}</span>', unsafe_allow_html=True)
        run = st.button("开始选股", type="primary", key="sc_run")
    if run:
        if not uni or not uni[0]:
            st.warning("请先指定股票")
            return
        prices, failed = load_many(uni[0], cfg)
        if failed:
            st.caption("未加载：" + "，".join(failed))
        if prices:
            picks = screen(prices, to_strategy(r), uni[1], fresh_days=int(fresh))
            st.session_state.picks = {"df": picks, "rule": rule, "total": len(prices)}
    p = st.session_state.get("picks")
    if not p:
        return
    df = p["df"]
    kpis([("入选股票", f"{len(df)}/{p['total']}", p["rule"], "neutral"),
          ("新信号", str(int(df["fresh"].sum())) if len(df) else "0", f"{fresh} 天内", "up")])
    if df.empty:
        st.info("当前没有股票满足该规则。")
        return
    show = df.assign(fresh=df["fresh"].map({True: "新", False: ""}))
    st.dataframe(pretty_table(show), hide_index=True, width="stretch", column_config={
        "symbol": "代码", "name": "名称", "date": "日期", "close": "收盘", "days_in_signal": "持续天数",
        "fresh": "新信号", "rsi14": "RSI14", "macd_hist": "MACD 柱", "ret_20d": "20日涨跌"})
    st.download_button("下载选股结果 CSV", df.to_csv(index=False).encode("utf-8-sig"), "screen.csv", "text/csv")
    if st.button("查看相关基金 →", key="sc_to_funds"):
        st.session_state.fund_symbols = " ".join(df["symbol"])
        st.info("已填入「相关基金」页，请切换过去查看。")


# ---------- tab: funds ----------

def tab_funds() -> None:
    st.markdown('<p class="note">基金持仓来自 AkShare（东方财富季报数据），需要联网。</p>', unsafe_allow_html=True)
    with card("fund-form"):
        text = st.text_area("股票代码或名称", st.session_state.get("fund_symbols", "600519"), key="fund_text")
        c1, c2 = st.columns(2)
        top = c1.number_input("推荐数量", 1, 100, 10, key="fund_top")
        etf_only = c2.toggle("只看 ETF", False, key="fund_etf")
        run = st.button("查询基金", type="primary", key="fund_run")
    if not run:
        return
    syms, bad = parse_symbols(text)
    if bad:
        st.warning("无法识别或匹配多只股票（请写全称或代码）：" + "、".join(bad))
    if not syms:
        return
    with st.spinner("查询基金持仓…"):
        try:
            if len(syms) == 1:
                h = load_holders(syms[0])
                if etf_only:
                    h = h[h["fund_name"].str.contains("ETF", case=False)]
                h = h.sort_values("weight_pct", ascending=False).head(int(top))
                kpis([("持有该股的基金", str(len(load_holders(syms[0]))), syms[0], "neutral")])
                st.dataframe(h, hide_index=True, width="stretch", column_config={
                    "fund_code": "基金代码", "fund_name": "基金名称", "weight_pct": st.column_config.NumberColumn(
                        "占净值比例(%)", format="%.2f"), "market_value": st.column_config.NumberColumn(
                        "持股市值", format="%.0f"), "report_date": st.column_config.DateColumn("报告期")})
            else:
                recs = load_fund_recs(tuple(syms), int(top) * (3 if etf_only else 1))
                if etf_only:
                    recs = recs[recs["is_etf"]]
                recs = recs.head(int(top))
                st.dataframe(recs, hide_index=True, width="stretch", column_config={
                    "fund_code": "基金代码", "fund_name": "基金名称", "share_class_codes": "份额代码",
                    "is_etf": "ETF", "picks_held": "持有入选股数", "total_weight_pct": st.column_config.NumberColumn(
                        "合计占净值(%)", format="%.2f"), "holdings": "持仓明细",
                    "latest_report": st.column_config.DateColumn("报告期")})
        except Exception as exc:
            st.error(f"查询失败：{exc}")


# ---------- main ----------

def main() -> None:
    st.set_page_config(page_title="A 股量化分析", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>A 股量化分析</h1><p>技术指标 · 规则回测 · 选股 · 相关基金。'
                '所有参数都可以调整，结果即时可见。</p></div>', unsafe_allow_html=True)
    cfg = sidebar()
    t1, t2, t3, t4, t5 = st.tabs(["个股分析", "规则库", "策略回测", "每日选股", "相关基金"])
    with t1:
        tab_stock(cfg)
    with t2:
        tab_rules()
    with t3:
        tab_backtest(cfg)
    with t4:
        tab_screen(cfg)
    with t5:
        tab_funds()


main()
