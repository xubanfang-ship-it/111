from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


APP_NAME = "Google Feed 广告项目 90天现金流模拟器"
SIM_DAYS = 90
TODAY_LABEL = "2026/07/04"


st.set_page_config(
    page_title="Google Feed Cashflow Control Console V3",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)


DEFAULTS = {
    "initial_cash": 625_000,
    "daily_spend_usd": 2_500,
    "fx": 7.20,
    "roi": 1.50,
    "delay_days": 45,
    "feed_count": 1,
    "volatility_pct": 0.0,
    "service_credit_usd": 300_000,
    "liquidity_multiplier": 2.50,
    "scenario": "Normal",
}


RANGES = {
    "initial_cash": (0, 50_000_000, 10_000, "%d"),
    "daily_spend_usd": (0, 1_000_000, 100, "%d"),
    "fx": (4.0, 10.0, 0.1, "%.2f"),
    "roi": (0.50, 2.00, 0.01, "%.2f"),
    "delay_days": (10, 90, 1, "%d"),
    "feed_count": (1, 100, 1, "%d"),
    "volatility_pct": (0.0, 30.0, 0.5, "%.1f"),
    "service_credit_usd": (0, 20_000_000, 10_000, "%d"),
    "liquidity_multiplier": (0.0, 10.0, 0.1, "%.2f"),
}


LABELS = {
    "initial_cash": "初始资金（RMB）",
    "daily_spend_usd": "单Feed日消耗目标（USD）",
    "fx": "汇率（RMB/USD）",
    "roi": "盈利模型（ROI）",
    "delay_days": "回款周期（天）",
    "feed_count": "Feed数量",
    "volatility_pct": "风险波动系数（%）",
    "service_credit_usd": "服务商垫款（USD）",
    "liquidity_multiplier": "流动资金倍数",
}


def init_state():
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
        if key in RANGES:
            st.session_state.setdefault(f"{key}_slider", value)
            st.session_state.setdefault(f"{key}_input", value)
            st.session_state.setdefault(f"{key}_quick", value)


def coerce_value(value, key):
    min_value, max_value, step, _ = RANGES[key]
    value = max(min_value, min(max_value, value))
    if isinstance(step, int) and isinstance(min_value, int) and isinstance(max_value, int):
        return int(round(value))
    return float(value)


def sync_all_keys(key, value):
    value = coerce_value(value, key)
    st.session_state[key] = value
    st.session_state[f"{key}_slider"] = value
    st.session_state[f"{key}_input"] = value
    st.session_state[f"{key}_quick"] = value


def sync_from_widget(key, source):
    sync_all_keys(key, st.session_state[f"{key}_{source}"])


def fmt_int(value):
    return f"{value:,.0f}"


def fmt_rmb(value):
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(value):,.0f}"


def fmt_usd(value):
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(value):,.0f}"


def pct(value):
    return f"{value:.0%}"


def scenario_adjustments(roi, delay_days, scenario):
    if scenario == "Risk":
        return roi * 0.80, delay_days
    if scenario == "Explosion":
        return roi * 0.70, min(90, delay_days + 15)
    return roi, delay_days


@st.cache_data(show_spinner=False)
def simulate_cashflow(
    initial_cash,
    daily_spend_usd,
    fx,
    roi,
    delay_days,
    feed_count,
    volatility_pct,
    scenario,
    days=SIM_DAYS,
):
    effective_roi, effective_delay = scenario_adjustments(roi, delay_days, scenario)
    day = np.arange(1, days + 1)
    noise = np.sin(day / 8.0) * (volatility_pct / 100)
    spend_usd = daily_spend_usd * feed_count * (1 + noise)
    spend_usd = np.maximum(spend_usd, 0)
    spend_rmb = spend_usd * fx

    queue = deque([0.0] * int(effective_delay), maxlen=int(effective_delay))
    revenue_rmb = np.zeros(days)
    cash_rmb = np.zeros(days)

    for i in range(days):
        delayed_spend_rmb = queue.popleft()
        revenue_rmb[i] = delayed_spend_rmb * effective_roi
        queue.append(spend_rmb[i])
        previous_cash = initial_cash if i == 0 else cash_rmb[i - 1]
        cash_rmb[i] = previous_cash - spend_rmb[i] + revenue_rmb[i]

    df = pd.DataFrame(
        {
            "Day": day,
            "日期": [f"7.{i}" if i <= 31 else f"8.{i - 31}" if i <= 62 else f"9.{i - 62}" for i in day],
            "Spend_USD": spend_usd,
            "Spend_RMB": spend_rmb,
            "Revenue_USD": revenue_rmb / fx,
            "Revenue_RMB": revenue_rmb,
            "Net_Cash_RMB": revenue_rmb - spend_rmb,
            "Cash_RMB": cash_rmb,
            "Safety_Buffer_RMB": cash_rmb - initial_cash * 0.20,
        }
    )
    return df


def risk_summary(df, initial_cash):
    min_idx = int(df["Cash_RMB"].idxmin())
    min_cash = float(df.loc[min_idx, "Cash_RMB"])
    min_day = int(df.loc[min_idx, "Day"])
    blowup_days = df.loc[df["Cash_RMB"] < 0, "Day"]
    warning_days = df.loc[df["Cash_RMB"] < initial_cash * 0.20, "Day"]
    blowup_day = int(blowup_days.iloc[0]) if not blowup_days.empty else None
    warning_day = int(warning_days.iloc[0]) if not warning_days.empty else None

    if min_cash < 0:
        status = "BLOWUP"
        status_cn = "爆仓"
        status_class = "danger"
    elif min_cash < initial_cash * 0.20:
        status = "WARNING"
        status_cn = "预警"
        status_class = "warn"
    else:
        status = "SAFE"
        status_cn = "安全"
        status_class = "safe"

    return {
        "status": status,
        "status_cn": status_cn,
        "status_class": status_class,
        "current_cash": float(df["Cash_RMB"].iloc[-1]),
        "min_cash": min_cash,
        "min_day": min_day,
        "blowup_day": blowup_day,
        "warning_day": warning_day,
        "funding_gap": max(0.0, -min_cash),
        "safety_gap": max(0.0, initial_cash * 0.20 - min_cash),
    }


def max_safe_feed_count(params):
    safe_feed = 0
    for feed in range(1, 101):
        df = simulate_cashflow(
            params["initial_cash"],
            params["daily_spend_usd"],
            params["fx"],
            params["roi"],
            params["delay_days"],
            feed,
            params["volatility_pct"],
            params["scenario"],
        )
        if df["Cash_RMB"].min() >= 0:
            safe_feed = feed
        else:
            break
    return safe_feed


def max_safe_daily_spend(params):
    def is_safe(candidate_spend):
        df = simulate_cashflow(
            params["initial_cash"],
            candidate_spend,
            params["fx"],
            params["roi"],
            params["delay_days"],
            params["feed_count"],
            params["volatility_pct"],
            params["scenario"],
        )
        return df["Cash_RMB"].min() >= 0

    low = 0.0
    high = max(params["daily_spend_usd"] * 2, 1.0)
    while is_safe(high) and high < 10_000_000:
        high *= 2
    for _ in range(40):
        mid = (low + high) / 2
        if is_safe(mid):
            low = mid
        else:
            high = mid
    return low * params["feed_count"]


def section_title(number, title):
    st.markdown(f'<div class="section-title">{number}、{title}</div>', unsafe_allow_html=True)


def kpi_card(title, value, color="blue", sub=""):
    st.markdown(
        f"""
        <div class="kpi-card {color}">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_main_chart(df, initial_cash):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_vrect(x0=0.5, x1=30.5, fillcolor="#eaf3ff", opacity=0.42, line_width=0)
    fig.add_vrect(x0=30.5, x1=60.5, fillcolor="#edf8ee", opacity=0.42, line_width=0)
    fig.add_vrect(x0=60.5, x1=90.5, fillcolor="#fff2df", opacity=0.42, line_width=0)
    fig.add_trace(
        go.Scatter(
            x=df["Day"],
            y=df["Cash_RMB"],
            name="累计现金余额（含垫款）",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#08a045", width=3),
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Day"],
            y=df["Cash_RMB"] - initial_cash,
            name="累计现金余额（不含垫款）",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#ff1f1f", width=3),
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Bar(
            x=df["Day"],
            y=-df["Spend_RMB"],
            name="每日投放（RMB）",
            marker_color="#1769ff",
            opacity=0.92,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=df["Day"],
            y=df["Revenue_RMB"],
            name="每日回款（RMB）",
            marker_color="#ff8c00",
            opacity=0.88,
        ),
        secondary_y=False,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#ff6b6b", opacity=0.55, secondary_y=True)
    fig.add_annotation(x=15, y=max(df["Cash_RMB"].max(), 1) * 0.72, text="一期稳定期（0-30天）<br>现金净流出", showarrow=False, font=dict(size=12, color="#172554"))
    fig.add_annotation(x=45, y=max(df["Cash_RMB"].max(), 1) * 0.72, text="二期扩张期（31-60天）<br>回款陆续到账", showarrow=False, font=dict(size=12, color="#172554"))
    fig.add_annotation(x=75, y=max(df["Cash_RMB"].max(), 1) * 0.72, text="三期稳定期（61-90天）<br>现金健康增长", showarrow=False, font=dict(size=12, color="#172554"))
    fig.update_layout(
        height=330,
        margin=dict(l=0, r=0, t=42, b=10),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="white",
        barmode="overlay",
        legend=dict(orientation="h", y=1.12, x=0.05, font=dict(size=10)),
        xaxis=dict(title="天数", dtick=5, gridcolor="rgba(148,163,184,.25)"),
        title=dict(text="", font=dict(size=14)),
    )
    fig.update_yaxes(title_text="金额（RMB）", secondary_y=False, tickformat=",", gridcolor="rgba(148,163,184,.20)")
    fig.update_yaxes(title_text="", secondary_y=True, tickformat=",", showgrid=False)
    return fig


def build_gauge(summary, initial_cash):
    value = summary["min_cash"]
    gauge_min = min(-initial_cash * 1.2, value * 1.15)
    gauge_max = max(initial_cash * 1.2, 1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"valueformat": ",.0f", "suffix": " RMB", "font": {"size": 22, "color": "#ff1f1f" if value < 0 else "#008a3d"}},
            title={"text": "现金最低点（含垫款）", "font": {"size": 14, "color": "#0f2d5c"}},
            gauge={
                "axis": {"range": [gauge_min, gauge_max], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": "#111827"},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [gauge_min, 0], "color": "#ef4444"},
                    {"range": [0, initial_cash * 0.2], "color": "#f59e0b"},
                    {"range": [initial_cash * 0.2, gauge_max], "color": "#22c55e"},
                ],
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=6, r=6, t=24, b=0), paper_bgcolor="rgba(255,255,255,0)")
    return fig


def html_table(headers, rows, class_name="model-table"):
    header_html = "".join(f"<th>{h}</th>" for h in headers)
    row_html = ""
    for row in rows:
        row_html += "<tr>" + "".join(f"<td class='{cell.get('class', '')}'>{cell.get('value', cell)}</td>" if isinstance(cell, dict) else f"<td>{cell}</td>" for cell in row) + "</tr>"
    return f"<table class='{class_name}'><thead><tr>{header_html}</tr></thead><tbody>{row_html}</tbody></table>"


def period_rows(df, params, summary):
    rows = []
    total_spend_usd = 0
    total_required_usd = 0
    total_required_rmb = 0
    total_cash_low = summary["min_cash"]
    for label, start, end in [("0-30天", 1, 30), ("31-60天", 31, 60), ("61-90天", 61, 90)]:
        part = df[(df["Day"] >= start) & (df["Day"] <= end)]
        daily_spend_usd = part["Spend_USD"].mean()
        monthly_spend_usd = part["Spend_USD"].sum()
        required_usd = monthly_spend_usd * params["liquidity_multiplier"]
        required_rmb = required_usd * params["fx"]
        cash_low = part["Cash_RMB"].min()
        total_spend_usd += monthly_spend_usd
        total_required_usd += required_usd
        total_required_rmb += required_rmb
        rows.append(
            [
                label,
                fmt_usd(daily_spend_usd),
                fmt_usd(monthly_spend_usd),
                f"{params['liquidity_multiplier']:.1f}",
                fmt_usd(required_usd),
                fmt_rmb(required_rmb),
                {"value": fmt_rmb(cash_low), "class": "neg" if cash_low < 0 else "pos"},
                {"value": f"≥ {fmt_rmb(required_rmb)}", "class": "need"},
            ]
        )
    rows.append(
        [
            "合计",
            "—",
            fmt_usd(total_spend_usd),
            "—",
            fmt_usd(total_required_usd),
            fmt_rmb(total_required_rmb),
            {"value": fmt_rmb(total_cash_low), "class": "neg" if total_cash_low < 0 else "pos"},
            {"value": f"≥ {fmt_rmb(total_required_rmb)}", "class": "need"},
        ]
    )
    return rows, total_required_rmb


def timeline_html(summary, params):
    warning_day = summary["warning_day"] or summary["min_day"]
    payback_day = min(SIM_DAYS, params["delay_days"])
    revenue_pressure_day = min(SIM_DAYS, payback_day + 10)
    stable_day = int(max(payback_day + 30, summary["min_day"] + 15))
    stable_day = min(SIM_DAYS, stable_day)
    events = [
        ("7.1", "开始投放", "现金开始流出", "blue", 8),
        (f"7.{warning_day}" if warning_day <= 31 else f"8.{warning_day - 31}", "第一个现金低点", f"预计第{warning_day}天左右", "red", 28),
        (f"8.{payback_day - 31}" if payback_day > 31 else f"7.{payback_day}", "开始回款", f"第{payback_day}天开始回款", "green", 45),
        (f"8.{revenue_pressure_day - 31}" if revenue_pressure_day <= 62 else f"9.{revenue_pressure_day - 62}", "回款安全覆盖支出", "现金垫稳定", "orange", 64),
        (f"9.{stable_day - 62}" if stable_day > 62 else f"8.{stable_day - 31}", "现金健康增长", "进入稳定期", "green", 80),
        ("9.30", "90天周期结束", "评估资金安全", "green", 94),
    ]
    items = "".join(
        f"<div class='tl-item' style='left:{pos}%'>"
        f"<div class='tl-date {color}'>{date}</div>"
        f"<div class='tl-dot {color}'></div>"
        f"<div class='tl-main'>{title}</div>"
        f"<div class='tl-sub'>{sub}</div>"
        f"</div>"
        for date, title, sub, color, pos in events
    )
    return f"<div class='timeline'><div class='tl-line'></div>{items}</div>"


def control_sidebar():
    st.sidebar.header("参数控制区")
    st.sidebar.caption("滑块 + 输入框实时驱动全局计算")
    for key in ["initial_cash", "daily_spend_usd", "fx", "roi", "delay_days", "feed_count", "volatility_pct"]:
        min_value, max_value, step, fmt = RANGES[key]
        st.sidebar.slider(
            LABELS[key],
            min_value=min_value,
            max_value=max_value,
            step=step,
            format=fmt,
            key=f"{key}_slider",
            on_change=sync_from_widget,
            args=(key, "slider"),
        )
        st.sidebar.number_input(
            f"{LABELS[key]} 输入框",
            min_value=min_value,
            max_value=max_value,
            step=step,
            format=fmt,
            key=f"{key}_input",
            label_visibility="collapsed",
            on_change=sync_from_widget,
            args=(key, "input"),
        )
def quick_number_input(key):
    min_value, max_value, step, fmt = RANGES[key]
    return st.number_input(
        LABELS[key],
        min_value=min_value,
        max_value=max_value,
        step=step,
        format=fmt,
        key=f"{key}_quick",
        on_change=sync_from_widget,
        args=(key, "quick"),
    )


st.markdown(
    """
    <style>
    .stApp {
        background: #f7fbff;
        color: #0b2345;
    }
    .block-container {
        padding: 0 18px 8px 18px;
        max-width: 1800px;
    }
    .main .block-container {
        padding-top: 0;
    }
    header[data-testid="stHeader"] {
        background: rgba(255,255,255,0);
        height: 0;
    }
    div[data-testid="stToolbar"] {
        display: none;
    }
    .topbar {
        background: linear-gradient(90deg, #08316e 0%, #0b3d83 48%, #092a5a 100%);
        color: white;
        height: 52px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-bottom: 3px solid #dbeafe;
        box-shadow: 0 3px 9px rgba(15, 23, 42, .18);
        margin: 0 -18px 12px -18px;
        position: relative;
    }
    .topbar-title {
        font-size: 24px;
        font-weight: 850;
        letter-spacing: 0;
    }
    .topbar-meta {
        position: absolute;
        right: 24px;
        top: 17px;
        font-size: 13px;
        opacity: .92;
        font-weight: 700;
    }
    .section-title {
        color: #003c91;
        font-weight: 850;
        font-size: 18px;
        margin: 8px 0 7px 0;
    }
    div[role="radiogroup"] {
        gap: 10px;
    }
    .mini-title {
        background: #245ca8;
        color: #fff;
        display: inline-block;
        padding: 5px 18px;
        border-radius: 3px;
        font-weight: 800;
        font-size: 14px;
        margin-bottom: 5px;
    }
    .model-table {
        width: 100%;
        border-collapse: collapse;
        background: rgba(255,255,255,.96);
        border: 1px solid #9eb7d8;
        font-size: 11px;
        color: #081a33;
        table-layout: fixed;
    }
    .model-table th {
        background: #e9f2ff;
        border: 1px solid #9eb7d8;
        padding: 6px 4px;
        text-align: center;
        font-weight: 850;
    }
    .model-table td {
        border: 1px solid #c8d7ea;
        padding: 5px 4px;
        text-align: center;
        font-weight: 650;
        word-break: break-word;
    }
    .model-table td:first-child {
        text-align: left;
        font-weight: 800;
    }
    .input-cell {
        background: #fff1bb;
        color: #5d3a00;
        font-weight: 850 !important;
    }
    .auto-cell {
        color: #24466f;
        background: #f8fbff;
        font-weight: 600 !important;
    }
    .pos {
        color: #009444 !important;
        font-weight: 900 !important;
    }
    .neg {
        color: #ff1717 !important;
        font-weight: 900 !important;
    }
    .need {
        color: #e11d48 !important;
        background: #fff0f0;
        font-weight: 900 !important;
    }
    .kpi-card {
        min-height: 78px;
        border: 1.5px solid #b7cbe4;
        border-radius: 5px;
        background: #ffffff;
        text-align: center;
        padding: 8px 6px 6px 6px;
        box-shadow: 0 2px 5px rgba(30,64,120,.08);
    }
    .kpi-card.green { border-color: #84c99a; background: linear-gradient(180deg, #ffffff, #f4fff7); }
    .kpi-card.orange { border-color: #e8c57d; background: linear-gradient(180deg, #ffffff, #fffaf0); }
    .kpi-card.purple { border-color: #b7a5ef; background: linear-gradient(180deg, #ffffff, #faf8ff); }
    .kpi-card.red { border-color: #f2a1a1; background: linear-gradient(180deg, #ffffff, #fff6f6); }
    .kpi-card.teal { border-color: #85d4c6; background: linear-gradient(180deg, #ffffff, #f2fffc); }
    .kpi-title {
        font-size: 11px;
        font-weight: 850;
        color: #0e3d76;
        min-height: 20px;
    }
    .kpi-value {
        font-size: 19px;
        font-weight: 900;
        margin-top: 7px;
        color: #0043b5;
    }
    .kpi-card.green .kpi-value { color: #008a3d; }
    .kpi-card.orange .kpi-value { color: #9a5a00; }
    .kpi-card.purple .kpi-value { color: #5b35b1; }
    .kpi-card.red .kpi-value { color: #ff1515; }
    .kpi-card.teal .kpi-value { color: #00796b; }
    .kpi-sub {
        color: #64748b;
        font-size: 11px;
        margin-top: 2px;
    }
    .note-red {
        color: #ff1d1d;
        font-weight: 850;
        font-size: 13px;
        margin-top: 4px;
    }
    .timeline {
        height: 78px;
        position: relative;
        background: #ffffff;
        border-radius: 5px;
        border: 1px solid transparent;
        margin-bottom: 6px;
    }
    .tl-line {
        position: absolute;
        top: 30px;
        left: 7%;
        right: 5%;
        border-top: 2px solid #84adff;
    }
    .tl-item {
        position: absolute;
        top: 2px;
        width: 118px;
        transform: translateX(-50%);
        text-align: center;
    }
    .tl-dot {
        width: 13px;
        height: 13px;
        border-radius: 99px;
        margin: 4px auto 4px auto;
        border: 3px solid white;
        box-shadow: 0 0 0 2px currentColor;
    }
    .tl-date { font-weight: 900; font-size: 13px; }
    .tl-main { color: #062d72; font-weight: 850; font-size: 12px; line-height: 1.15; }
    .tl-sub { color: #49627f; font-size: 11px; line-height: 1.15; }
    .blue { color: #2563eb; background: #2563eb; }
    .red { color: #ef4444; background: #ef4444; }
    .green { color: #16a34a; background: #16a34a; }
    .orange { color: #f59e0b; background: #f59e0b; }
    .tl-date.blue, .tl-date.red, .tl-date.green, .tl-date.orange {
        background: transparent;
    }
    .flow-box {
        border: 1px solid #a8c3e4;
        border-radius: 5px;
        background: linear-gradient(180deg, #f8fbff, #ffffff);
        min-height: 250px;
        padding: 14px 14px;
    }
    .flow-row {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        margin-top: 24px;
    }
    .flow-node {
        border: 1px solid #b7d3f4;
        background: #edf6ff;
        border-radius: 7px;
        padding: 16px 18px;
        font-size: 16px;
        font-weight: 900;
        text-align: center;
        color: #003c91;
    }
    .flow-node.orange-node {
        background: #fff5df;
        border-color: #f1cc83;
        color: #c2410c;
    }
    .flow-arrow {
        font-size: 28px;
        color: #064c9d;
        font-weight: 900;
    }
    .flow-formula {
        margin: 26px auto 0 auto;
        width: 210px;
        border-radius: 7px;
        border: 1px solid #e9c766;
        background: #fff1ab;
        color: #111827;
        text-align: center;
        padding: 13px;
        font-weight: 900;
    }
    .summary-card {
        min-height: 138px;
        border-radius: 7px;
        border: 1px solid #d6e3f5;
        padding: 14px 18px;
        background: #fff;
        font-size: 13px;
        line-height: 1.65;
    }
    .summary-card.green-bg { background: #f1fbf4; }
    .summary-card.orange-bg { background: #fff7ea; }
    .summary-card.blue-bg { background: #f2f7ff; }
    .summary-card.purple-bg { background: #f7f4ff; }
    .summary-head {
        font-size: 17px;
        font-weight: 900;
        margin-bottom: 5px;
        color: #003c91;
    }
    .bottom-control {
        border-top: 1px solid #d7e2f1;
        background: #fffdf8;
        padding: 8px 12px 2px 12px;
        margin: 8px -18px -8px -18px;
    }
    .stNumberInput label {
        color: #111827 !important;
        font-weight: 800 !important;
        font-size: 12px !important;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #cbd8e9;
        border-radius: 6px;
        padding: 8px 10px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #b7c8df;
        border-radius: 4px;
    }
    .refresh-hint {
        text-align: center;
        color: #ff1616;
        font-weight: 900;
        font-size: 12px;
        margin-top: -4px;
    }
    @media (max-width: 1100px) {
        .topbar-title { font-size: 21px; }
        .topbar-meta { display: none; }
        .kpi-value { font-size: 18px; }
        .timeline { height: 210px; }
        .tl-line { display: none; }
        .tl-item { position: static; transform: none; width: 100%; margin-bottom: 5px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


init_state()
control_sidebar()

st.markdown(
    f"""
    <div class="topbar">
        <div class="topbar-title">{APP_NAME}（含备款余额与各周期资金需求）</div>
        <div class="topbar-meta">可编辑版本 ｜ 更新日期：{TODAY_LABEL}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

scenario_cols = st.columns([1, 2.8, 6], gap="small")
with scenario_cols[0]:
    st.markdown("<b style='color:#003c91;'>Scenario Switch</b>", unsafe_allow_html=True)
with scenario_cols[1]:
    st.radio("Scenario Switch", ["Normal", "Risk", "Explosion"], key="scenario", horizontal=True, label_visibility="collapsed")

params = {key: st.session_state[key] for key in DEFAULTS}
effective_roi, effective_delay = scenario_adjustments(params["roi"], params["delay_days"], params["scenario"])
df = simulate_cashflow(
    params["initial_cash"],
    params["daily_spend_usd"],
    params["fx"],
    params["roi"],
    params["delay_days"],
    params["feed_count"],
    params["volatility_pct"],
    params["scenario"],
)
summary = risk_summary(df, params["initial_cash"])
safe_feed = max_safe_feed_count(params)
safe_spend_usd = max_safe_daily_spend(params)
period_table_rows, total_required_rmb = period_rows(df, params, summary)

total_spend_usd = df["Spend_USD"].sum()
total_revenue_usd = df["Revenue_USD"].sum()
total_profit_usd = total_revenue_usd - total_spend_usd
avg_daily_profit_usd = total_profit_usd / SIM_DAYS
monthly_spend_usd = params["daily_spend_usd"] * params["feed_count"] * 30
used_credit_usd = min(params["service_credit_usd"], monthly_spend_usd * params["liquidity_multiplier"])
remaining_credit_usd = params["service_credit_usd"] - used_credit_usd
current_returning_usd = total_revenue_usd
expected_recovery_days = effective_delay
cash_floor = summary["min_cash"]
cash_floor_class = "neg" if cash_floor < 0 else "pos"

top_left, top_right = st.columns([0.92, 2.55], gap="medium")
with top_left:
    st.markdown('<div class="mini-title">一、核心参数输入区（可编辑）</div>', unsafe_allow_html=True)
    param_rows = [
        ["单Feed成熟目标（USD）", {"value": fmt_usd(params["daily_spend_usd"]), "class": "input-cell"}, "单个Feed稳定后日均投放"],
        ["汇率（USD→RMB）", {"value": f"{params['fx']:.2f}", "class": "input-cell"}, f"1 美元 = {params['fx']:.2f} 人民币"],
        ["服务商垫放金额（USD）", {"value": fmt_usd(params["service_credit_usd"]), "class": "input-cell"}, "服务商提供的垫款金额"],
        ["回款周期（天）", {"value": str(params["delay_days"]), "class": "input-cell"}, "投放后回款周期"],
        ["我们的盈利模型", {"value": pct(params["roi"] - 1), "class": "input-cell"}, f"ROI = {params['roi']:.2f}"],
        ["流动资金倍数", {"value": f"{params['liquidity_multiplier']:.2f}", "class": "input-cell"}, "月投放额 × 流动资金倍数"],
        ["模拟天数", {"value": str(SIM_DAYS), "class": "input-cell"}, "现金流模拟总天数"],
    ]
    st.markdown(html_table(["参数项", "数值（可修改）", "说明（自动理解）"], param_rows), unsafe_allow_html=True)
    st.markdown('<div class="note-red">* 只需修改黄色单元格，所有图表和结果自动更新</div>', unsafe_allow_html=True)

with top_right:
    kpi_cols = st.columns(6, gap="small")
    with kpi_cols[0]:
        kpi_card("累计投放（USD）", fmt_usd(total_spend_usd), "blue")
    with kpi_cols[1]:
        kpi_card("累计回款（USD）", fmt_usd(total_revenue_usd), "green")
    with kpi_cols[2]:
        kpi_card("累计净利润（USD）", fmt_usd(total_profit_usd), "purple")
    with kpi_cols[3]:
        kpi_card("ROI（回款/投放）", f"{effective_roi:.2f}", "orange")
    with kpi_cols[4]:
        kpi_card("平均每日净利润（USD）", fmt_usd(avg_daily_profit_usd), "teal")
    with kpi_cols[5]:
        kpi_card("现金最低点（RMB）", fmt_rmb(cash_floor), "red")

    section_title("二", "服务商垫款使用情况")
    credit_cols = st.columns(6, gap="small")
    with credit_cols[0]:
        kpi_card("垫款总额度（USD）", fmt_usd(params["service_credit_usd"]), "green")
    with credit_cols[1]:
        kpi_card("已使用垫款（USD）", fmt_usd(used_credit_usd), "green")
    with credit_cols[2]:
        kpi_card("剩余可用垫款（USD）", fmt_usd(remaining_credit_usd), "red" if remaining_credit_usd <= 0 else "green")
    with credit_cols[3]:
        kpi_card("垫款循环周期（天）", str(effective_delay), "green")
    with credit_cols[4]:
        kpi_card("当前在途回款（USD）", fmt_usd(current_returning_usd), "green")
    with credit_cols[5]:
        kpi_card("预计垫款回笼时间（天）", str(expected_recovery_days), "green")


mid_left, mid_right = st.columns([1.78, 1.02], gap="medium")
with mid_left:
    section_title("三", "90天现金流趋势总图")
    st.plotly_chart(build_main_chart(df, params["initial_cash"]), use_container_width=True, config={"displayModeBar": False})

with mid_right:
    section_title("四", "备款余额与各周期资金需求")
    st.markdown(
        html_table(
            ["周期", "日投放（USD）", "月投放（USD）", "流动资金倍数", "所需备款（USD）", "所需备款（RMB）", "现金最低点（RMB）", "备款充足需求（RMB）"],
            period_table_rows,
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='note-red'>建议总备款 ≥ 月投放额 × {params['liquidity_multiplier']:.1f} × 3个月 = {fmt_rmb(total_required_rmb)} RMB</div>",
        unsafe_allow_html=True,
    )


section_title("五", "现金流关键节点时间轴")
st.markdown(timeline_html(summary, params), unsafe_allow_html=True)


lower_left, lower_mid, lower_right = st.columns([1.28, 1.18, 1.42], gap="large")
with lower_left:
    section_title("六", "90天每日现金流明细（前15天示例）")
    detail_df = df.head(15).copy()
    detail_df["日投放（USD）"] = detail_df["Spend_USD"].round(0).astype(int)
    detail_df["日投放（RMB）"] = detail_df["Spend_RMB"].round(0).astype(int)
    detail_df["日回款（USD）"] = detail_df["Revenue_USD"].round(0).astype(int)
    detail_df["日回款（RMB）"] = detail_df["Revenue_RMB"].round(0).astype(int)
    detail_df["剩余安全垫（RMB）"] = detail_df["Safety_Buffer_RMB"].round(0).astype(int)
    detail_df["是否低于安全线"] = np.where(detail_df["Safety_Buffer_RMB"] < 0, "是", "否")
    show_df = detail_df[["Day", "日期", "日投放（USD）", "日投放（RMB）", "日回款（USD）", "日回款（RMB）", "剩余安全垫（RMB）", "是否低于安全线"]]
    st.dataframe(show_df, hide_index=True, use_container_width=True, height=280)
    st.markdown(
        f"<div class='note-red'>注：第{params['delay_days']}天后开始回款，回款金额 = 延迟投放金额 × ROI</div>",
        unsafe_allow_html=True,
    )

with lower_mid:
    section_title("七", f"回款时间轴说明（{effective_delay}天回款周期）")
    st.markdown(
        f"""
        <div class="flow-box">
            <div class="flow-row">
                <div class="flow-node">投放支出<br>（第N天）<br><span style="color:#0057ff;">-$X</span></div>
                <div class="flow-arrow">→</div>
                <div style="font-weight:900;color:#003c91;">{effective_delay}天延迟</div>
                <div class="flow-arrow">→</div>
                <div class="flow-node orange-node">回款收入<br>（第N+{effective_delay}天）<br><span style="color:#ff1f1f;">+$X × {effective_roi:.2f}</span></div>
            </div>
            <div class="flow-formula">盈利 = 投放 × {(effective_roi - 1):.0%}<br>ROI = {effective_roi:.2f}</div>
            <div style="font-size:12px;margin-top:22px;color:#233b59;">注：回款金额 = 投放金额 × ROI，现金流按队列延迟结构逐日释放。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with lower_right:
    section_title("八", "资金安全分析")
    gauge_col, table_col = st.columns([.95, 1.25], gap="medium")
    with gauge_col:
        st.plotly_chart(build_gauge(summary, params["initial_cash"]), use_container_width=True, config={"displayModeBar": False})
    with table_col:
        standard_rows = [
            ["备款合规", f"≥ 月投放额 × {params['liquidity_multiplier']:.1f} × 3月", fmt_rmb(total_required_rmb), f"≥{fmt_rmb(total_required_rmb)}", "达标" if params["service_credit_usd"] * params["fx"] >= total_required_rmb else "不足"],
            ["现金最低点", "≥ 初始资金 × 20%", fmt_rmb(summary["min_cash"]), f"≥{fmt_rmb(params['initial_cash'] * .2)}", "达标" if summary["min_cash"] >= params["initial_cash"] * .2 else "预警"],
            ["回款周期", "≤ 45天", str(effective_delay), "≤45天", "达标" if effective_delay <= 45 else "预警"],
            ["ROI（回款率）", "= 回款 / 投放", f"{effective_roi:.2f}", "≥1.20", "达标" if effective_roi >= 1.2 else "预警"],
            ["最大安全Feed", "现金不低于0", str(safe_feed), f"当前{params['feed_count']}", "达标" if params["feed_count"] <= safe_feed else "不足"],
        ]
        rows = []
        for row in standard_rows:
            rows.append(row[:-1] + [{"value": row[-1], "class": "pos" if row[-1] == "达标" else "neg"}])
        st.markdown(html_table(["指标", "计算方式", "当前值", "安全标准", "状态"], rows), unsafe_allow_html=True)


final_cols = st.columns(4, gap="medium")
with final_cols[0]:
    st.markdown(
        f"""
        <div class="summary-card green-bg">
            <div class="summary-head">九、核心结论</div>
            □ 90天累计净利润：<b>{fmt_usd(total_profit_usd)} USD</b><br>
            □ ROI：<b>{effective_roi:.2f}</b>，状态：<b>{summary['status']}</b><br>
            □ 现金最低点：<b class="{cash_floor_class}">{fmt_rmb(summary['min_cash'])} RMB</b><br>
            □ 建议总备款：<b>{fmt_rmb(total_required_rmb)} RMB</b><br>
            □ 最大安全Feed数量：<b>{safe_feed}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
with final_cols[1]:
    st.markdown(
        f"""
        <div class="summary-card orange-bg">
            <div class="summary-head">十、风险等级说明</div>
            <span class="pos">低风险：</span>现金余额充足，回款稳定<br>
            <span style="color:#f59e0b;font-weight:900;">中风险：</span>现金低于安全水位，需关注回款<br>
            <span class="neg">高风险：</span>现金余额为负，存在爆仓风险<br>
            当前等级：<b class="{cash_floor_class}">{summary['status_cn']}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
with final_cols[2]:
    expand_text = "可继续小步扩量" if params["feed_count"] < safe_feed and summary["status"] == "SAFE" else "暂缓扩量"
    st.markdown(
        f"""
        <div class="summary-card blue-bg">
            <div class="summary-head">十一、优化建议</div>
            1. 投放扩张：<b>{expand_text}</b><br>
            2. ROI目标：建议维持 <b>1.50+</b><br>
            3. 回款周期：优先控制在 <b>45天以内</b><br>
            4. 风险预判：每日监控现金最低点
        </div>
        """,
        unsafe_allow_html=True,
    )
with final_cols[3]:
    st.markdown(
        f"""
        <div class="summary-card purple-bg">
            <div class="summary-head">十二、下一步行动</div>
            1. 完善垫款放款：当前缺口 <b>{fmt_rmb(summary['funding_gap'])} RMB</b><br>
            2. 启动投放，重点关注第 <b>{summary['min_day']}</b> 天现金流<br>
            3. 第45天后关注回款匹配情况<br>
            4. 定期复盘，动态调整投放策略
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown('<div class="bottom-control">', unsafe_allow_html=True)
bottom_cols = st.columns([1.15, 1, 1, 1, 1, 1, 1, .95], gap="large")
with bottom_cols[0]:
    st.markdown("<b>快速参数调整区<br>（可直接修改）</b>", unsafe_allow_html=True)
with bottom_cols[1]:
    quick_number_input("daily_spend_usd")
with bottom_cols[2]:
    quick_number_input("fx")
with bottom_cols[3]:
    quick_number_input("service_credit_usd")
with bottom_cols[4]:
    quick_number_input("delay_days")
with bottom_cols[5]:
    quick_number_input("roi")
with bottom_cols[6]:
    quick_number_input("liquidity_multiplier")
with bottom_cols[7]:
    if st.button("刷新所有数据", type="primary", use_container_width=True):
        st.rerun()
    st.markdown('<div class="refresh-hint">修改参数后自动刷新</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)
