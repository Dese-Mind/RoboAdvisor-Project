from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import os
import html
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

from kyc_engine import (
    CGU_ENDPOINT, CGU_MODELS, MAX_ANSWER_CHARS, OPEN_QUESTIONS, QUESTIONS,
    ContributionMethod, DebtType, Dependents, FinancialInputs, GoalInputs, GoalType,
    IncomeStability, InvestmentExperience, InvestorProfile, PersonalBackground, TrafficLight,
    build_investor_profile,
)


TRADING_DAYS = 252
DEFAULT_TICKERS = ["AAPL", "SPY", "TLT", "GLD", "VNQ", "SGOV"]
DEFAULT_MARKET_WEIGHTS = [0.20, 0.30, 0.15, 0.10, 0.10, 0.15]
DEFAULT_DEFENSIVE_TICKERS = {"SGOV", "BIL", "SHV"}
MARKET_RISK_AVERSION = 2.5

st.set_page_config(
    page_title="KYC × Black–Litterman 理財機器人",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] { background: transparent !important; }
    .hero { background: linear-gradient(135deg, #0b1f3a, #164e63); padding: 2.2rem 2.5rem; border-radius: 22px; margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(11,31,58,.15); }
    .hero h1 { color: #fff !important; margin: 0 0 .5rem; font-size: 2.25rem; }
    .hero p { color: #cbd5e1 !important; margin: 0; line-height: 1.6; }
    [data-testid="stMetric"] { border: 1px solid #e2e8f0; border-radius: 14px; padding: 12px; background: #fff; }
    [data-testid="stMetricLabel"] p { color: #475569; font-weight: 700; }
    .profile-card { border: 1px solid #dbeafe; background: #eff6ff; border-radius: 16px; padding: 1rem 1.2rem; height: 100%; }
    .feedback-card { border: 1px solid #e2e8f0; background: #fff; border-radius: 14px; padding: 1rem 1.1rem; min-height: 145px; box-shadow: 0 3px 12px rgba(15,23,42,.04); }

    .profile-summary { display:flex; gap:1.1rem; align-items:center; flex-wrap:wrap;
        color:#24435d; font-size:.92rem; font-weight:650; margin:.5rem 0 1.1rem; }
    .light, .level-badge { border-radius:99px; padding:.25rem .7rem; font-size:.78rem; font-weight:700; }
    .light-red, .level-badge.low { color:#b33d46; background:#fff0f0; }
    .light-yellow, .level-badge.moderate { color:#95600c; background:#fff6dc; }
    .light-green, .level-badge.high { color:#087968; background:#e1f7ef; }
    .diagnostic-border { border-radius:19px; padding:1.5px; height:100%;
        background:linear-gradient(120deg,#2bc1ac,#e9f5f1 55%,#8fdce1); }
    .diagnostic-border.blue { background:linear-gradient(120deg,#65a9ed,#edf6ff 55%,#9ec8fb); }
    .diagnostic-border.violet { background:linear-gradient(120deg,#a28ce0,#f5f0ff 55%,#c2b1ed); }
    .diagnostic-card { background:#fff; border-radius:18px; min-height:155px;
        padding:1.15rem 1.25rem; box-shadow:0 8px 24px rgba(31,63,81,.06); }
    .diagnostic-head { display:flex; justify-content:space-between; align-items:center; gap:.5rem;
        color:#315266; font-size:.88rem; font-weight:700; }
    .diagnostic-value { color:#102f45; font-size:2rem; font-weight:750; letter-spacing:-.04em; margin:.42rem 0 .05rem; }
    .diagnostic-detail { color:#627c8c; font-size:.82rem; line-height:1.45; }
    .insight-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.7rem; }
    .insight-card { border-radius:13px; padding:.8rem .9rem; min-height:112px; border-left:4px solid #31ad9e;
        background:#eaf8f5; overflow-wrap:anywhere; }
    .insight-card.amber { border-color:#dda449; background:#fff8e9; }
    .insight-card.blue { border-color:#5ea9df; background:#edf7fe; }
    .insight-card.violet { border-color:#9c8ad4; background:#f4f0fd; }
    .insight-card.coral { border-color:#df8078; background:#fff1ef; }
    .insight-card.mint { border-color:#70b995; background:#eff9f2; }
    .insight-label { color:#244558; font-size:.82rem; font-weight:750; display:flex; align-items:center; gap:.4rem; }
    .insight-icon { font-size:1rem; }
    .insight-body { margin-top:.42rem; color:#405e6d; font-size:.82rem; line-height:1.55; white-space:pre-wrap; }
    @media(max-width:700px) { .insight-grid { grid-template-columns:1fr; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================== 資料與 BL 核心 ==============================
def parse_tickers(text: str) -> list[str]:
    result: list[str] = []
    for item in text.replace("，", ",").split(","):
        ticker = item.strip().upper()
        if ticker and ticker not in result:
            result.append(ticker)
    return result


def normalise_weights(values: Iterable[float], n_assets: int) -> np.ndarray:
    weights = np.asarray(list(values), dtype=float)
    if len(weights) != n_assets or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        return np.ones(n_assets) / n_assets
    total = weights.sum()
    return weights / total if total > 0 else np.ones(n_assets) / n_assets


@st.cache_data(ttl=3600, show_spinner="正在下載並整理歷史價格資料…")
def download_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    end_inclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        list(tickers), start=start, end=end_inclusive, interval="1d",
        auto_adjust=True, progress=False, threads=False, group_by="column",
    )
    if raw is None or raw.empty:
        raise ValueError("查不到資料，請確認日期區間或股票代號。")
    if isinstance(raw.columns, pd.MultiIndex):
        level_zero = set(raw.columns.get_level_values(0))
        level_one = set(raw.columns.get_level_values(1))
        if "Close" in level_zero:
            prices = raw["Close"].copy()
        elif "Close" in level_one:
            prices = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise ValueError("下載結果找不到 Close 欄位。")
    elif "Close" in raw.columns:
        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]
    else:
        raise ValueError("下載結果找不到 Close 欄位。")
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(axis=1, how="all").dropna(how="any")
    prices.columns = [str(column).upper() for column in prices.columns]
    if prices.shape[1] < 2 or prices.shape[0] < 60:
        raise ValueError("有效資料不足。請至少使用兩檔有效標的，且日期區間需包含約 60 個交易日。")
    return prices


def build_statistics(prices: pd.DataFrame, risk_free_rate: float) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if returns.shape[0] < 30:
        raise ValueError("有效日報酬資料不足，無法估計共變異數矩陣。")
    historical_excess = returns.mean().to_numpy() * TRADING_DAYS - risk_free_rate
    covariance = returns.cov().to_numpy() * TRADING_DAYS
    covariance = (covariance + covariance.T) / 2 + np.eye(len(covariance)) * 1e-10
    return returns, historical_excess, covariance


def make_views(
    tickers: list[str], absolute_asset: str, absolute_excess: float,
    relative_long: str, relative_short: str, relative_spread: float,
) -> tuple[np.ndarray, np.ndarray]:
    absolute = np.zeros(len(tickers))
    absolute[tickers.index(absolute_asset)] = 1.0
    relative = np.zeros(len(tickers))
    relative[tickers.index(relative_long)] = 1.0
    relative[tickers.index(relative_short)] = -1.0
    return np.vstack([absolute, relative]), np.array([absolute_excess, relative_spread])


def black_litterman_posterior(
    pi: np.ndarray, covariance: np.ndarray, p_matrix: np.ndarray,
    q_vector: np.ndarray, tau: float, confidences: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    confidence = np.clip(np.asarray(list(confidences), dtype=float), 0.10, 0.95)
    view_variance = np.diag(p_matrix @ covariance @ p_matrix.T)
    omega = np.diag(((1 - confidence) / confidence) * tau * np.maximum(view_variance, 1e-12))
    tau_sigma = tau * covariance
    middle = p_matrix @ tau_sigma @ p_matrix.T + omega
    adjustment = tau_sigma @ p_matrix.T @ np.linalg.solve(middle, q_vector - p_matrix @ pi)
    return pi + adjustment, omega


def optimise_portfolio(
    expected_excess: np.ndarray,
    covariance: np.ndarray,
    profile: InvestorProfile,
    defensive_mask: np.ndarray,
) -> np.ndarray:
    """以 KYC 限制求長倉均值–變異數解，先檢查最低可達波動。"""
    limits = profile.constraints
    defensive = np.asarray(defensive_mask, dtype=bool)
    if defensive.shape != expected_excess.shape or not defensive.any():
        raise ValueError("有效標的中缺少防禦／流動性資產。請加入同幣別現金或短天期高信用品質資產。")
    risky_vector = (~defensive).astype(float)
    defensive_vector = defensive.astype(float)
    ones = np.ones(len(expected_excess))
    initial = defensive_vector / defensive_vector.sum()
    bounds = [(0.0, 1.0)] * len(ones)
    tolerance = 1e-8

    def variance(weights: np.ndarray) -> float:
        return float(weights @ covariance @ weights)

    def variance_gradient(weights: np.ndarray) -> np.ndarray:
        return 2 * (covariance @ weights)

    def weights_feasible(weights: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(weights))
            and np.all(weights >= -tolerance)
            and np.all(weights <= 1.0 + tolerance)
            and abs(ones @ weights - 1.0) <= tolerance
            and risky_vector @ weights <= limits.max_risky_weight + tolerance
            and defensive_vector @ weights >= limits.min_defensive_weight - tolerance
        )

    linear_constraints = [
        {"type": "eq", "fun": lambda w: ones @ w - 1.0, "jac": lambda _w: ones},
        {"type": "ineq", "fun": lambda w: limits.max_risky_weight - risky_vector @ w,
         "jac": lambda _w: -risky_vector},
        {"type": "ineq", "fun": lambda w: defensive_vector @ w - limits.min_defensive_weight,
         "jac": lambda _w: defensive_vector},
    ]
    options = {"maxiter": 500, "ftol": 1e-12}
    max_variance = limits.max_annual_volatility**2
    if variance(initial) > max_variance:
        minimum = minimize(
            variance, initial, jac=variance_gradient, method="SLSQP", bounds=bounds,
            constraints=linear_constraints, options=options,
        )
        if not minimum.success or not weights_feasible(minimum.x):
            raise ValueError("最低波動求解失敗，請檢查資產資料與配置限制。")
        initial = minimum.x
        if variance(initial) > max_variance + tolerance:
            minimum_vol = np.sqrt(max(variance(initial), 0))
            raise ValueError(
                f"此資產池的最低年化波動為 {minimum_vol:.2%}，高於 KYC 上限 "
                f"{limits.max_annual_volatility:.2%}。請檢查防禦資產及報酬幣別。"
            )

    constraints = [
        *linear_constraints,
        {"type": "ineq", "fun": lambda w: max_variance - variance(w),
         "jac": lambda w: -variance_gradient(w)},
    ]
    risk_aversion = profile.risk_aversion_A

    def objective(weights: np.ndarray) -> float:
        return float(0.5 * risk_aversion * variance(weights) - weights @ expected_excess)

    def objective_gradient(weights: np.ndarray) -> np.ndarray:
        return risk_aversion * (covariance @ weights) - expected_excess

    result = minimize(
        objective, initial, jac=objective_gradient, method="SLSQP", bounds=bounds,
        constraints=constraints, options=options,
    )
    if not result.success or not weights_feasible(result.x) or variance(result.x) > max_variance + tolerance:
        raise ValueError("配置求解失敗或違反 KYC 限制。請檢查資產池與資料品質。")
    return result.x


def portfolio_metrics(weights: np.ndarray, expected_excess: np.ndarray, covariance: np.ndarray, rf: float) -> dict[str, float]:
    excess_return = float(weights @ expected_excess)
    volatility = float(np.sqrt(max(weights @ covariance @ weights, 0.0)))
    return {"expected_return": rf + excess_return, "volatility": volatility, "sharpe": excess_return / volatility if volatility > 1e-12 else np.nan}


def calculate_model_results(
    market_weights: np.ndarray, historical_excess: np.ndarray, covariance: np.ndarray,
    profile: InvestorProfile, delta_market: float, defensive_mask: np.ndarray,
    tau: float, p_matrix: np.ndarray, q_vector: np.ndarray, confidences: Iterable[float],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """以市場風險趨避係數建立先驗，以個人 A 求投資人配置。"""
    pi = delta_market * covariance @ market_weights
    mu_bl, _ = black_litterman_posterior(pi, covariance, p_matrix, q_vector, tau, confidences)
    weights = {
        "Market Prior": market_weights,
        "傳統 MVO": optimise_portfolio(historical_excess, covariance, profile, defensive_mask),
        "Black–Litterman": optimise_portfolio(mu_bl, covariance, profile, defensive_mask),
    }
    return weights, pi, mu_bl


def sensitivity_frame(
    tickers: list[str], pi: np.ndarray, covariance: np.ndarray, p_matrix: np.ndarray,
    q_vector: np.ndarray, tau: float, confidence_two: float, profile: InvestorProfile,
    defensive_mask: np.ndarray,
) -> pd.DataFrame:
    """針對觀點 1 信心掃描相同 KYC 限制下的 BL 配置。"""
    rows = []
    for confidence_one in np.linspace(0.10, 0.90, 17):
        mu_bl, _ = black_litterman_posterior(pi, covariance, p_matrix, q_vector, tau, [confidence_one, confidence_two])
        weights = optimise_portfolio(mu_bl, covariance, profile, defensive_mask)
        for ticker, weight in zip(tickers, weights):
            rows.append({"觀點 1 信心 (%)": confidence_one * 100, "資產": ticker, "BL 權重 (%)": weight * 100})
    return pd.DataFrame(rows)


# ============================== 圖表 ==============================
def plot_layout(fig, height: int = 430):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=20, r=20, t=55, b=20), legend_title_text="", hovermode="x unified")
    return fig


def plot_radar(scores: dict[str, float]):
    """以雙層半透明色與數值標籤呈現五構面。"""
    categories = list(scores)
    values = [scores[key] for key in categories]
    closed_categories = categories + categories[:1]
    closed_values = values + values[:1]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=closed_values, theta=closed_categories, fill="toself",
        fillcolor="rgba(68, 179, 179, .19)", line=dict(color="#149c99", width=3),
        mode="lines", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[v * .70 for v in closed_values], theta=closed_categories, fill="toself",
        fillcolor="rgba(80, 140, 211, .20)", line=dict(color="rgba(80,140,211,.08)"),
        mode="lines", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatterpolar(
        r=values, theta=categories, mode="markers+text",
        marker=dict(color="#167c91", size=8, line=dict(color="#fff", width=2)),
        text=[f"{value:.0f}" for value in values], textposition="top center",
        textfont=dict(color="#144a60", size=12), hovertemplate="%{theta} %{r:.1f}<extra></extra>",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 115], tickvals=[0, 25, 50, 75, 100],
                                   gridcolor="#dce9ef", linecolor="#dce9ef", tickfont=dict(size=9)),
                   angularaxis=dict(gridcolor="#e3eef2", linecolor="#dce9ef", tickfont=dict(color="#355768")),
                   bgcolor="#f8fcfc"),
        showlegend=False, height=410, margin=dict(l=55, r=55, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

def plot_correlation_heatmap(corr: pd.DataFrame):
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, text=np.round(corr.values, 2), texttemplate="%{text}", colorscale="RdBu_r", zmin=-1, zmax=1, hovertemplate="資產 X: %{x}<br>資產 Y: %{y}<br>相關係數: %{z:.2f}<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed")
    return fig


# ============================== 側邊欄模型設定 ==============================
def reset_cgu_connection_status() -> None:
    """側欄設定改動後，下一次提交會取得對應的連線結果。"""
    st.session_state.pop("kyc_cgu_connection_status", None)


profile: InvestorProfile | None = st.session_state.get("investor_profile_v3")
with st.sidebar:
    st.header("⚙️ 模型設定")
    st.subheader("資產與資料區間")
    ticker_text = st.text_input("美股代號（以逗號分隔）", value=", ".join(DEFAULT_TICKERS))
    tickers = parse_tickers(ticker_text)
    if len(tickers) < 2:
        st.error("至少需要 2 檔有效標的，才能建立相對觀點。")
        st.stop()
    start_date = st.date_input("資料開始日", value=date(2021, 10, 1), key="start_date")
    end_date = st.date_input("資料結束日", value=date(2026, 10, 1), key="end_date")
    if start_date >= end_date:
        st.error("資料開始日必須早於資料結束日。")
        st.stop()

    st.subheader("BL 核心參數")
    risk_free_rate = st.slider("無風險利率 Rf", 0.0, 10.0, 4.0, 0.5, format="%.1f%%") / 100
    tau = st.slider("先驗不確定性尺度 τ", 0.01, 0.50, 0.05, 0.01, format="%.2f")
    st.caption(f"市場先驗風險趨避係數 δ_market = {MARKET_RISK_AVERSION:.1f}")
    defensive_tickers = DEFAULT_DEFENSIVE_TICKERS.intersection(tickers)
    if defensive_tickers:
        st.caption("防禦／流動性標的（美元）｜" + "、".join(sorted(defensive_tickers)))
    else:
        st.caption("資產池需包含 SGOV、BIL 或 SHV 等已分類的美元短期國庫券 ETF。")

    st.subheader("市場基準權重")
    market_weight_text = st.text_input("依序輸入權重", value=", ".join(f"{value:.2f}" for value in DEFAULT_MARKET_WEIGHTS), help="權重會自動正規化；數量不符時使用等權重。")
    try:
        raw_market_weights = [float(value.strip()) for value in market_weight_text.replace("，", ",").split(",") if value.strip()]
    except ValueError:
        raw_market_weights = []
    market_weights = normalise_weights(raw_market_weights, len(tickers))
    st.caption("已自動正規化為總和 100%。" if len(raw_market_weights) == len(tickers) else "權重數量與資產數量不符，目前使用等權重。")

    with st.expander("投資人觀點與信心旋鈕", expanded=True):
        absolute_default = "AAPL" if "AAPL" in tickers else tickers[0]
        absolute_asset = st.selectbox("觀點 1｜絕對觀點資產", tickers, index=tickers.index(absolute_default))
        absolute_excess = st.slider("觀點 1｜預期年化超額報酬", -20, 30, 10, 1, format="%d%%") / 100
        confidence_one = st.slider("觀點 1｜信心水準 c1", 10, 95, 70, 5, format="%d%%") / 100
        relative_default_long = "SPY" if "SPY" in tickers else tickers[0]
        relative_default_short = "TLT" if "TLT" in tickers else tickers[1]
        relative_long = st.selectbox("觀點 2｜看多資產 A", tickers, index=tickers.index(relative_default_long))
        short_options = [ticker for ticker in tickers if ticker != relative_long]
        if relative_default_short not in short_options:
            relative_default_short = short_options[0]
        relative_short = st.selectbox("觀點 2｜看空資產 B", short_options, index=short_options.index(relative_default_short))
        relative_spread = st.slider("觀點 2｜預期超額報酬差距", -20, 30, 3, 1, format="%d%%") / 100
        confidence_two = st.slider("觀點 2｜信心水準 c2", 10, 95, 50, 5, format="%d%%") / 100

    with st.expander("🤖 CGU LLM 語意診斷設定", expanded=True):
        cgu_url = st.text_input(
            "API Base URL", value=CGU_ENDPOINT, key="kyc_cgu_url",
            on_change=reset_cgu_connection_status,
            help="支援 HTTPS 基底網址或完整 Chat Completions 端點。金鑰會傳送至這個網址。",
        )
        cgu_model = st.selectbox(
            "模型名稱", CGU_MODELS, index=0, key="kyc_cgu_model",
            on_change=reset_cgu_connection_status,
        )
        cgu_api_key = st.text_input(
            "CGU API Key", value=os.getenv("CGU_API_KEY", ""), type="password",
            key="kyc_cgu_key", on_change=reset_cgu_connection_status,
        ).strip()



# ============================== 主畫面：KYC ==============================
st.markdown("<div class='hero'><h1>📊 理財機器人：KYC × Black–Litterman 配置平台</h1><p>用投資目標、財務能力與行為問卷建立風險畫像，再結合市場觀點求解符合 KYC 限制的配置。</p></div>", unsafe_allow_html=True)

st.header("一、客戶風險屬性問卷")
with st.expander("填寫 KYC 問卷", expanded=profile is None):
    goal_options = {
        "退休規劃": GoalType.RETIREMENT,
        "購屋頭期款": GoalType.HOME,
        "資產穩健增值": GoalType.GROWTH,
        "子女教育金": GoalType.EDUCATION,
        "緊急預備金": GoalType.EMERGENCY,
        "其他（自行輸入）": GoalType.OTHER,
    }
    goal_label = st.selectbox("投資目的", list(goal_options), key="v4_goal")
    goal_description = st.text_input("其他投資目的", key="v4_goal_text") if goal_options[goal_label] is GoalType.OTHER else ""
    with st.form("kyc_form_v3"):
        def money(label: str, key: str, default: float = 0.0, minimum: float = 0.0) -> int:
            """介面用萬元，回傳四捨五入至元的金額。"""
            amount = st.number_input(
                f"{label}（萬元，新臺幣）", min_value=minimum, value=default,
                step=0.1, format="%.4f", key=f"v3_{key}",
            )
            return round(amount * 10_000)

        st.subheader("基本個人與家庭背景")
        one, two = st.columns(2)
        with one:
            age = st.number_input("年齡", min_value=18, max_value=100, value=30, step=1)
            income_stability = st.selectbox(
                "職業與收入穩定度", list(IncomeStability), index=1, format_func=lambda item: item.value,
            )
            dependents = st.selectbox("家庭撫養人數", list(Dependents), format_func=lambda item: item.value)
        with two:
            experience = st.selectbox(
                "投資經驗年數", list(InvestmentExperience), format_func=lambda item: item.value,
            )
            contribution_method = st.selectbox(
                "預計投入方式", list(ContributionMethod), index=2, format_func=lambda item: item.value,
                help="若只打算單筆投入，請將每月投入填為 0；若只打算定期定額且沒有本金，請將現有本金填為 0。",
            )

        st.subheader("投資目標")
        goal = goal_options[goal_label]
        one, two = st.columns(2)
        with one:
            target_amount = money("目標金額", "target", 800.0, 0.0001)
            principal = money("現有可投資本金", "principal", 100.0)
        with two:
            monthly_contribution = money("每月定期投入", "contribution", 2.0)
            horizon_years = st.number_input(
                "距離目標（年 / Years）", min_value=0.1, value=15.0, step=0.5, format="%.2f",
                help="可填小數年。計算時乘以 12，四捨五入至最接近的整月。",
            )

        st.subheader("客觀財務能力")
        st.caption("月支出包含例行還款；流動資產填可供生活調度的金額。請先保留短期用款及緊急預備金，再填可投資本金。")
        one, two = st.columns(2)
        with one:
            annual_income = money("年收入（稅後）", "income", 120.0)
            monthly_expenses = money("每月支出", "expenses", 4.5)
            cash_needed = money("一年內大額現金需求（例行支出以外）", "cash_needed")
            debt_labels = st.multiselect(
                "負債類型", ["無負債", "房屋貸款", "汽車貸款", "就學貸款", "信用貸款", "信用卡循環"],
                default=["無負債"], key="v4_debt_labels",
            )
            debt_notes = st.text_input("其他負債補充說明（選填）", key="v4_debt_notes")
        with two:
            liquid = money("流動資產", "liquid", 80.0)
            real_estate = money("不動產市值", "property")
            total_debt = money("總負債餘額", "debt")

        st.subheader("行為損失容忍度")
        columns = st.columns(2)
        choices: dict[str, int] = {}
        for index, question in enumerate(QUESTIONS):
            with columns[index // 6]:
                choice = st.radio(
                    f"{question.id}｜{question.prompt}", list(range(len(question.choices))),
                    format_func=lambda item, question=question: question.choices[item].text,
                    index=None, key=f"v3_{question.id}",
                )
                if choice is not None:
                    choices[question.id] = choice

        st.subheader("情境補充問答（開放式，選填）")
        st.caption("使用 CGU 時會傳送有填寫的開放式回答及結構化雷達分數，請勿在回答內填寫可識別個資。")
        st.caption("已偵測到 CGU API Key。" if cgu_api_key else "尚未偵測到 CGU API Key。")
        cgu_connection = st.empty()
        open_answers = {
            key: st.text_area(f"{key}｜{prompt}", max_chars=MAX_ANSWER_CHARS, key=f"v3_{key}")
            for key, prompt in OPEN_QUESTIONS.items()
        }
        use_cgu = st.checkbox("允許傳送上述資料給 CGU 做補充診斷", value=True, key="v3_use_cgu")
        submitted = st.form_submit_button("計算風險畫像", type="primary")

if submitted:
    unanswered = [question.id for question in QUESTIONS if question.id not in choices]
    if unanswered:
        st.error(f"請完成後再送出。尚未回答 {'、'.join(unanswered)}。")
        st.stop()
    if "無負債" in debt_labels and (len(debt_labels) > 1 or total_debt > 0):
        st.error("「無負債」不可與其他負債類型或負債餘額同時填寫。")
        st.stop()
    debt_mapping = {
        "房屋貸款": DebtType.LONG_MORTGAGE,
        "汽車貸款": DebtType.OTHER,
        "就學貸款": DebtType.OTHER,
        "信用貸款": DebtType.OTHER,
        "信用卡循環": DebtType.HIGH_INTEREST,
    }
    debt_types = tuple(dict.fromkeys(debt_mapping[label] for label in debt_labels if label in debt_mapping))
    horizon_months = int((Decimal(str(horizon_years)) * 12).to_integral_value(rounding=ROUND_HALF_UP))
    try:
        with st.spinner("正在計算風險畫像…"):
            profile = build_investor_profile(
                GoalInputs.from_months(goal, target_amount, principal, monthly_contribution, horizon_months,
                                       goal_description=goal_description.strip()),
                FinancialInputs(annual_income, monthly_expenses, liquid, real_estate, total_debt,
                                debt_types, cash_needed, tuple(debt_labels), debt_notes.strip()),
                choices, open_answers,
                background=PersonalBackground(age, income_stability, dependents, experience, contribution_method),
                api_key=cgu_api_key, model=cgu_model, api_url=cgu_url, use_cgu=use_cgu,
            )
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.session_state["investor_profile_v3"] = profile
    st.session_state["kyc_cgu_connection_status"] = (profile.cgu_status, profile.diagnostic_note)

last_cgu = st.session_state.get("kyc_cgu_connection_status")
if last_cgu is None:
    connection_note = "尚未連線。填寫開放題並送出後會顯示診斷結果。" if cgu_api_key else "目前可使用本機規則。"
    cgu_connection.caption(connection_note)
elif last_cgu[0] == "connected":
    cgu_connection.success(last_cgu[1])
elif last_cgu[0] in {"invalid_url", "http_error", "network_error", "invalid_response"}:
    cgu_connection.warning(last_cgu[1])
else:
    cgu_connection.caption(last_cgu[1])

if profile is None:
    st.info("完成問卷後即可取得配置。")
    st.stop()

light_labels = {TrafficLight.RED: "紅燈", TrafficLight.YELLOW: "黃燈", TrafficLight.GREEN: "綠燈"}
level_labels = {"Low": "低", "Moderate": "中", "High": "高"}
level_colors = {"Low": "low", "Moderate": "moderate", "High": "high"}
limits = profile.constraints
st.subheader("風險畫像")
st.markdown(
    f'<div class="profile-summary"><span class="light light-{profile.traffic_light.value.lower()}">'
    f'{light_labels[profile.traffic_light]}</span> '
    f'<span>綜合風險 {profile.risk_score:.1f} / 100</span>'
    f'<span>風險趨避係數 A {profile.risk_aversion_A:.2f}</span></div>',
    unsafe_allow_html=True,
)

need_notes = {
    "cashflow_funded": "最後一筆月投入已涵蓋目標。",
    "unfunded": "目前投入條件無法靠複利達標。",
    "below_numeric_range": "所需報酬低於可表示範圍。",
    "above_numeric_range": "所需報酬高於可表示範圍。",
}
need_value = f"{profile.risk_need.required_ror:.2%}" if profile.risk_need.required_ror is not None else "—"
need_detail = "所需有效年化報酬" if profile.risk_need.required_ror is not None else need_notes[profile.risk_need.status]
ability = profile.risk_ability
emergency = "—" if ability.emergency_months is None else f"{ability.emergency_months:.1f} 個月"
savings = "—" if ability.savings_rate is None else f"{ability.savings_rate:.1%}"
diagnostics = (
    ("需求", "客觀風險需求", profile.risk_need.level.value, need_value, need_detail, "teal"),
    ("能力", "客觀財務能力", ability.level.value, emergency, f"緊急預備金　·　儲蓄率 {savings}", "blue"),
    ("行為", "主觀行為容忍度", profile.behavioral_level.value, f"{profile.behavioral_score:.1f}", "修正後行為分數 / 100", "violet"),
)
diagnostic_columns = st.columns(3)
for column, (_, title, level, value, detail, tone) in zip(diagnostic_columns, diagnostics):
    with column:
        st.markdown(
            f'<div class="diagnostic-border {tone}"><div class="diagnostic-card">'
            f'<div class="diagnostic-head"><span>{title}</span>'
            f'<span class="level-badge {level_colors[level]}">{level_labels[level]}</span></div>'
            f'<div class="diagnostic-value">{html.escape(value)}</div>'
            f'<div class="diagnostic-detail">{html.escape(detail)}</div></div></div>',
            unsafe_allow_html=True,
        )
st.caption(
    f"高風險上限 {limits.max_risky_weight:.0%}　·　防禦下限 {limits.min_defensive_weight:.0%}　·　"
    f"年化波動上限 {limits.max_annual_volatility:.1%}　·　再平衡帶 ±{limits.rebalance_band * 100:.0f} 個百分點"
)
for reason in profile.reasons:
    st.text(reason)

radar_col, feedback_col = st.columns([1, 1.6], gap="large", vertical_alignment="center")
with radar_col:
    st.markdown("##### 行為構面")
    st.plotly_chart(plot_radar(profile.radar_scores), width="stretch", config={"displayModeBar": False})
    if not profile.q12_observed:
        st.caption("Q12 缺乏可用的熊市行為紀錄。")
with feedback_col:
    card_specs = (
        ("current_emotional_state", "情境情緒反應", "🫧", "teal"),
        ("behavioral_alert", "行為提醒", "✦", "amber"),
        ("personalized_advice", "行為計畫", "↗", "blue"),
        ("background_context", "個人背景判讀", "◎", "violet"),
        ("suitability_advice", "配置執行", "◈", "coral"),
        ("goal_adjustment", "目標調整", "⚑", "mint"),
    )
    cards = []
    for key, label, icon, color in card_specs:
        body = profile.feedback.get(key)
        if not body:
            body = "目前目標所需報酬與風險能力相容。" if key == "goal_adjustment" else "目前沒有可顯示的資料。"
        cards.append(
            f'<article class="insight-card {color}"><div class="insight-label">'
            f'<span class="insight-icon">{icon}</span>{label}</div>'
            f'<div class="insight-body">{html.escape(body)}</div></article>'
        )
    st.markdown('<div class="insight-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

if profile.llm_raw_error:
    with st.expander("CGU 診斷錯誤詳情"):
        st.code(profile.llm_raw_error)

with st.expander("財務指標與行為偏差"):
    def format_ratio(value: float | None, spec: str) -> str:
        """在零分母時顯示無法計算。"""
        return "無法計算" if value is None else format(value, spec)

    ability = profile.risk_ability
    background = profile.personal_background
    if background is not None:
        st.caption(
            f"{background.income_stability.value}（{ability.income_stability_adjustment:+.0f} 分）｜"
            f"撫養 {background.dependents.value}（{ability.dependents_adjustment:+.0f} 分）｜"
            f"預計{background.contribution_method.value}"
        )
    financial_cols = st.columns(4)
    financial_cols[0].metric("緊急預備金月數", format_ratio(ability.emergency_months, ".1f"))
    financial_cols[1].metric("保留近期用款後月數", format_ratio(ability.emergency_months_after_cash_need, ".1f"))
    financial_cols[2].metric("一年內用款／流動資產", format_ratio(ability.liquidity_ratio, ".1%"))
    financial_cols[3].metric("儲蓄率", format_ratio(ability.savings_rate, ".1%"))
    bias_columns = st.columns(4)
    bias_labels = ("損失規避", "從眾傾向", "過度自信", "焦慮訊號")
    for column, label, value in zip(bias_columns, bias_labels, profile.behavioral_biases.values()):
        column.metric(label, f"{value:.0f} / 100")
    st.caption(f"開放式行為分數修正 {profile.llm_score_adjustment:+.1f} 分")


# ============================== 主畫面：BL / MVO 看板 ==============================
st.header("二、BL / MVO 投資組合")
st.caption("配置估計以價格資料幣別（範例資產為美元）計算，問卷目標使用新臺幣。比較目標與配置報酬前，須統一幣別並納入匯率效果。")
st.caption("Market Prior 為市場基準。個人 KYC 配置限制適用於 MVO、BL 與敏感度分析。防禦名單以外的標的全數計入高風險部位。")
try:
    prices = download_prices(tuple(tickers), str(start_date), str(end_date))
    valid_tickers = list(prices.columns)
    missing = [ticker for ticker in tickers if ticker not in valid_tickers]
    if missing:
        st.warning(f"以下代號沒有可用資料，已自動排除：{', '.join(missing)}")
    returns, historical_excess, covariance = build_statistics(prices[valid_tickers], risk_free_rate)
    valid_market_weights = normalise_weights([market_weights[tickers.index(ticker)] for ticker in valid_tickers], len(valid_tickers))
    if len(valid_tickers) < 2:
        raise ValueError("缺少至少兩個有價格資料的標的，無法建立相對觀點。")
    defensive_mask = np.array([ticker in defensive_tickers for ticker in valid_tickers], dtype=bool)
    resolved_absolute = absolute_asset if absolute_asset in valid_tickers else valid_tickers[0]
    resolved_long = relative_long if relative_long in valid_tickers else next(
        ticker for ticker in valid_tickers if ticker != relative_short
    )
    resolved_short = relative_short if relative_short in valid_tickers else next(
        ticker for ticker in valid_tickers if ticker != resolved_long
    )
    p_matrix, q_vector = make_views(
        valid_tickers, resolved_absolute, absolute_excess, resolved_long, resolved_short, relative_spread,
    )
    weights, pi, mu_bl = calculate_model_results(
        valid_market_weights, historical_excess, covariance, profile, MARKET_RISK_AVERSION,
        defensive_mask, tau, p_matrix, q_vector, [confidence_one, confidence_two],
    )
except Exception as error:
    st.error(f"資料下載或模型計算失敗：{error}")
    st.stop()

st.caption(f"資料期間：{prices.index.min().date()} 至 {prices.index.max().date()}｜有效交易日：{len(returns):,}｜個人 A={profile.risk_aversion_A:.2f}｜有效資產：{', '.join(valid_tickers)}")
expected_excess_by_model = {"Market Prior": pi, "傳統 MVO": historical_excess, "Black–Litterman": mu_bl}
metrics = {model: portfolio_metrics(model_weights, expected_excess_by_model[model], covariance, risk_free_rate) for model, model_weights in weights.items()}

metric_cols = st.columns(3)
for column, model in zip(metric_cols, ["Market Prior", "傳統 MVO", "Black–Litterman"]):
    with column:
        st.markdown(f"**{model}**")
        st.metric("年化預期報酬率", f"{metrics[model]['expected_return']:.2%}")
        st.metric("年化波動度", f"{metrics[model]['volatility']:.2%}")
        st.metric("夏普比率", f"{metrics[model]['sharpe']:.2f}")

st.subheader("資產配置權重比較")
weight_rows = [{"模型": model, "資產": ticker, "權重 (%)": weight * 100} for model, values in weights.items() for ticker, weight in zip(valid_tickers, values)]
weight_fig = px.bar(pd.DataFrame(weight_rows), x="資產", y="權重 (%)", color="模型", barmode="group", text_auto=".1f", color_discrete_sequence=["#64748b", "#f59e0b", "#2563eb"])
weight_fig.update_yaxes(title="權重 (%)", ticksuffix="%")
st.plotly_chart(plot_layout(weight_fig), width="stretch", config={"displayModeBar": False})

st.subheader("預期報酬率演變")
return_data = pd.DataFrame({"資產": valid_tickers, "歷史平均報酬": historical_excess + risk_free_rate, "市場隱含報酬 π": pi + risk_free_rate, "BL 後驗報酬 μ_BL": mu_bl + risk_free_rate}).melt(id_vars="資產", var_name="估計方式", value_name="年化報酬")
return_fig = px.bar(return_data, x="資產", y="年化報酬", color="估計方式", barmode="group", text_auto=".1%", color_discrete_sequence=["#94a3b8", "#f59e0b", "#2563eb"])
return_fig.update_yaxes(title="年化報酬率", tickformat=".1%")
st.plotly_chart(plot_layout(return_fig), width="stretch", config={"displayModeBar": False})

st.subheader("觀點 1 信心水準敏感度分析")
try:
    sensitivity = sensitivity_frame(
        valid_tickers, pi, covariance, p_matrix, q_vector, tau, confidence_two, profile, defensive_mask,
    )
except ValueError as error:
    st.warning(f"敏感度分析未完成：{error}")
else:
    sensitivity_fig = px.line(sensitivity, x="觀點 1 信心 (%)", y="BL 權重 (%)", color="資產",
                              markers=True, color_discrete_sequence=px.colors.qualitative.Safe)
    sensitivity_fig.update_xaxes(title="觀點 1 信心水準", ticksuffix="%", range=[10, 90])
    sensitivity_fig.update_yaxes(title="BL 最適權重", ticksuffix="%")
    st.plotly_chart(plot_layout(sensitivity_fig, height=470), width="stretch", config={"displayModeBar": False})

st.subheader("完整數據明細")
detail = pd.DataFrame({"資產": valid_tickers, "歷史平均超額報酬": historical_excess, "市場隱含超額報酬 π": pi, "BL 後驗超額報酬 μ_BL": mu_bl, "Market Prior 權重": weights["Market Prior"], "傳統 MVO 權重": weights["傳統 MVO"], "BL 權重": weights["Black–Litterman"]})
display_detail = detail.copy()
for column in display_detail.columns[1:]:
    display_detail[column] = display_detail[column].map(lambda value: f"{value:.2%}")
st.dataframe(display_detail, width="stretch", hide_index=True)
st.download_button("⬇️ 下載 CSV 明細", data=detail.to_csv(index=False).encode("utf-8-sig"), file_name="black_litterman_portfolio_detail.csv", mime="text/csv")

with st.expander("模型說明", expanded=False):
    st.markdown("""
    - KYC 問卷先以主觀偏好、行為問卷與財務硬限制判定保守型／穩健型／積極型。
    - 風險屬性會自動連動 BL：保守型 δ=4.0、穩健型 δ=2.5、積極型 δ=1.2。
    - 市場均衡超額報酬：`π = δ × Σ × w_mkt`；信心不確定性：`ω² = ((1-c)/c) × (τ × PΣPᵀ)`。
    - 傳統 MVO 使用歷史平均超額報酬；BL 使用結合問卷 δ 與投資人觀點後的 μ_BL。
    - 三種組合皆限制權重總和為 1 且禁止放空。
    """)
