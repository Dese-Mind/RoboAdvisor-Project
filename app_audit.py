"""指導教授與研究團隊用的 KYC、ML–BL、回測與壓力測試稽核後台。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from backtest_engine import BacktestConfig, BacktestResult, _offline_data, run_backtest
from config import (
    AUDIT_CLIENT_PROFILE_OPTION, DEFAULT_ASSETS, DEFAULT_BACKTEST_YEARS, DEFAULT_INITIAL_CASH,
    DEFAULT_MONTHLY_TRAINING_PERIODS, DEFAULT_QUARTERLY_TRAINING_PERIODS,
    MIN_MONTHLY_TRAINING_PERIODS, MAX_MONTHLY_TRAINING_PERIODS,
    DEFAULT_RANDOM_SEED, DEFAULT_RISK_FREE_RATE, DEFAULT_TAU, DEFAULT_TRANSACTION_COST_RATE,
    RISKY_ASSET_CLASSES, TRADING_DAYS, asset_class, parse_symbols, valid_symbols,
)
from kyc_engine import (
    QUESTIONS, ContributionMethod, DebtType, Dependents, FinancialInputs, GoalInputs,
    GoalType, IncomeStability, InvestmentExperience, InvestorProfile, PersonalBackground,
    TrafficLight, build_investor_profile,
)
from ml_bl_engine import (
    Allocation, EngineConfig, MarketDataError, MarketEstimate, MarketSnapshot, SYNTHETIC_SOURCE,
    YAHOO_SOURCE, download_market_snapshot, estimate_allocation, latest_us_data_cutoff, market_snapshot,
    required_history_months,
)

COLORS = {"Benchmark": "#8291a7", "KYC MVO": "#4d71cf", "KYC ML-BL": "#11a397"}
MODES = {
    "波動狀態相依 Regime 70/30": "regime",
    "F+M 等權": "equal",
    "純市場型 ML": "market",
    "純基本面 ML": "fundamental",
}
PRESETS = (
    "測試對象 A（紅燈：高負債衝動型年輕人）",
    "測試對象 B（黃燈：高薪保守型醫師）",
    "測試對象 C（綠燈：理性平衡型工程師）",
)
METRIC_LABELS = {
    "total_return": "累積總報酬", "cagr": "CAGR", "annual_volatility": "年化波動",
    "sharpe": "Sharpe", "sortino": "Sortino", "max_drawdown": "最大回撤",
    "annual_turnover": "年化單邊換手率", "total_transaction_cost": "累計交易成本",
}


@st.cache_data(show_spinner="正在準備測試畫像…")
def build_presets() -> dict[str, InvestorProfile]:
    """以 KYC 的原始輸入和評分規則建立三份可重現的測試畫像。"""
    strong = {q.id: max(i for i, choice in enumerate(q.choices) if choice.score is not None) for q in QUESTIONS}
    cautious = dict(strong, Q1=0, Q5=1, Q7=0, Q11=0, Q12=0)
    profiles = [
        build_investor_profile(
            GoalInputs(GoalType.GROWTH, 3_000_000, 30_000, 500, 5),
            FinancialInputs(600_000, 49_000, 80_000, 0, 700_000, (DebtType.HIGH_INTEREST,), 150_000),
            strong, background=PersonalBackground(
                25, IncomeStability.EMPLOYED, Dependents.NONE,
                InvestmentExperience.ONE_TO_THREE, ContributionMethod.COMBINED,
            ), api_key="", use_cgu=False,
        ),
        build_investor_profile(
            GoalInputs(GoalType.RETIREMENT, 15_000_000, 2_000_000, 20_000, 20),
            FinancialInputs(5_000_000, 140_000, 5_000_000, 28_000_000, 0, (), 300_000),
            cautious, background=PersonalBackground(
                42, IncomeStability.EMPLOYED, Dependents.NONE,
                InvestmentExperience.FIVE_PLUS, ContributionMethod.COMBINED,
            ), api_key="", use_cgu=False,
        ),
        build_investor_profile(
            GoalInputs(GoalType.RETIREMENT, 15_000_000, 2_000_000, 20_000, 20),
            FinancialInputs(1_800_000, 65_000, 1_500_000, 0, 0, (), 100_000),
            strong, background=PersonalBackground(
                35, IncomeStability.STABLE, Dependents.NONE,
                InvestmentExperience.FIVE_PLUS, ContributionMethod.COMBINED,
            ), api_key="", use_cgu=False,
        ),
    ]
    if [p.traffic_light for p in profiles] != [TrafficLight.RED, TrafficLight.YELLOW, TrafficLight.GREEN]:
        raise RuntimeError("預設畫像與 KYC 引擎的紅黃綠分類不一致，請檢查輸入。")
    return dict(zip(PRESETS, profiles))


def settings_sidebar() -> dict[str, Any]:
    """取得實驗參數，保存純值供 Streamlit 重跑時比較。"""
    with st.sidebar:
        st.header("回測設定")
        st.caption("先選擇畫像、期間與行情，其他條件可在進階設定調整。")
        imported = st.session_state.get("audit_client_profile")
        choices = (AUDIT_CLIENT_PROFILE_OPTION, *PRESETS) if isinstance(imported, InvestorProfile) else PRESETS
        if st.session_state.get("audit_profile_selection") not in choices:
            st.session_state["audit_profile_selection"] = PRESETS[0]
        preset = st.selectbox("測試畫像", choices, key="audit_profile_selection")
        years = int(st.number_input(
            "回測年數", min_value=1, max_value=10, value=DEFAULT_BACKTEST_YEARS, step=1,
            help="回測起點之前也需要足夠行情訓練模型；歷史不足時將顯示較短的實際回測期間。",
        ))
        frequency = st.selectbox("再平衡頻率", ("每月", "每季"))
        source = st.selectbox("行情資料", (YAHOO_SOURCE, SYNTHETIC_SOURCE))
        symbols_text = st.text_input("投資標的池", ", ".join(DEFAULT_ASSETS), key="audit_assets_text",
                                     help="輸入 Yahoo Finance 代號，以逗號分隔；未知標的歸類為股票。")
        symbols = parse_symbols(symbols_text)
        if not valid_symbols(symbols):
            st.error("請輸入至少兩個有效的投資標的。")
            st.stop()
        with st.expander("進階設定｜模型與交易成本", expanded=False):
            if frequency == "每月":
                training_periods = int(st.number_input(
                    "模型訓練期間（月）", min_value=MIN_MONTHLY_TRAINING_PERIODS,
                    max_value=MAX_MONTHLY_TRAINING_PERIODS, value=DEFAULT_MONTHLY_TRAINING_PERIODS,
                    step=1, key="audit_training_months",
                    help="每個決策日使用最近指定月數訓練，與回測年數不同。",
                ))
            else:
                training_periods = int(st.number_input(
                    "模型訓練期間（季）", min_value=4, max_value=40,
                    value=DEFAULT_QUARTERLY_TRAINING_PERIODS, step=1, key="audit_training_quarters",
                    help="每季為一期；每個決策日使用最近指定季數訓練。",
                ))
            st.caption("訓練時間越長，需要更多共同歷史行情；不足時請縮短期間或更換標的。")
            execution = st.selectbox("成交價格基準", ("收盤價", "隔日開盤價"))
            bps = float(st.number_input("單邊交易成本（bps）", min_value=0.0, max_value=1000.0,
                                        value=DEFAULT_TRANSACTION_COST_RATE * 10_000, step=1.0))
            mode = st.selectbox("AI 訊號整合模式", list(MODES))
            st.caption(f"初始本金 US$ {DEFAULT_INITIAL_CASH:,.0f}｜Rf {DEFAULT_RISK_FREE_RATE:.0%}｜"
                       f"τ {DEFAULT_TAU:g}｜隨機種子 {DEFAULT_RANDOM_SEED}")
    return {"preset": preset, "years": years, "frequency": frequency, "training_periods": training_periods, "execution": execution,
            "bps": bps, "mode": MODES[mode], "source": source, "symbols": symbols}


def engine_config(settings: dict[str, Any], tau: float = DEFAULT_TAU) -> EngineConfig:
    """Build a consistent model for current estimates and historical backtests."""
    if settings["frequency"] == "每季":
        return EngineConfig(frequency="Q", training_periods=settings.get("training_periods", DEFAULT_QUARTERLY_TRAINING_PERIODS), calibration_periods=6,
                            integration_mode=settings["mode"], tau=tau)
    return EngineConfig(training_periods=settings.get("training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS),
                        integration_mode=settings["mode"], tau=tau)


@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(
    years: int, source: str, symbols: tuple[str, ...], cutoff: pd.Timestamp | None, *, require_open: bool,
    model: EngineConfig = EngineConfig(),
) -> MarketSnapshot:
    """下載同調整基準的開收盤和成交量，或產生固定種子行情。"""
    if source == SYNTHETIC_SOURCE:
        close, opens, volume = _offline_data()
        missing = [ticker for ticker in symbols if ticker not in close.columns]
        if missing:
            raise MarketDataError("固定種子合成行情不含：" + "、".join(missing) + "。可改用預設標的池。")
        return market_snapshot(close, opens, volume, symbols, close.index[-1], source, require_open=require_open)
    if cutoff is None:
        raise ValueError("Yahoo Finance 行情須指定截止日。")
    start = cutoff - pd.DateOffset(years=years, months=required_history_months(model) + 1)
    return download_market_snapshot(
        symbols, start, cutoff, require_open=require_open,
        warmup_before=cutoff,
    )


def latest_estimate(
    data: dict[str, Any], profile: InvestorProfile, model: EngineConfig,
) -> tuple[MarketEstimate, Allocation]:
    """以當期相同估計搭配 KYC 限制求解投組。"""
    estimate, allocation = estimate_allocation(
        data["close"], profile, volume=data["volume"], as_of=data["end"], config=model,
    )
    if allocation.weights is None:
        raise ValueError(f"權重求解失敗：{allocation.message}")
    return estimate, allocation


def backtest(
    data: dict[str, Any], profile: InvestorProfile, settings: dict[str, Any], tau: float = DEFAULT_TAU,
) -> BacktestResult:
    """固定行情快照與所有設定，只在要求時改變 τ。"""
    config = BacktestConfig(
        model=engine_config(settings, tau),
        execution="open" if settings["execution"] == "隔日開盤價" else "close",
        transaction_cost_rate=settings["bps"] / 10_000,
    )
    start = data["end"] - pd.DateOffset(years=settings["years"])
    return run_backtest(
        data["close"], profile, volume=data["volume"], execution_prices=data["open"],
        start=start, end=data["end"], config=config, allow_shorter_history=True,
    )


def show_profile(profile: InvestorProfile) -> None:
    """展示 KYC 需求、能力、行為與硬性約束。"""
    a, b, c, d = st.columns(4)
    a.metric("適合性", profile.traffic_light.value)
    b.metric("客觀風險需求", profile.risk_need.level.value)
    c.metric("客觀風險能力", profile.risk_ability.level.value)
    d.metric("主觀行為容忍度", profile.behavioral_level.value)
    limits = profile.constraints
    st.caption(
        f"風險分數 {profile.risk_score:.1f}｜A {profile.risk_aversion_A:.3f}｜"
        f"高風險上限 {limits.max_risky_weight:.0%}｜防禦下限 {limits.min_defensive_weight:.0%}｜"
        f"波動上限 {limits.max_annual_volatility:.1%}｜再平衡帶 {limits.rebalance_band:.1%}"
    )
    with st.expander("檢視畫像依據"):
        for reason in profile.reasons:
            st.write(reason)


def show_estimate(estimate: MarketEstimate, allocation: Allocation, model: EngineConfig) -> None:
    """顯示雙通道分數、校準、BL 後驗與約束配置。"""
    st.subheader("ML 訊號與 Black–Litterman 校準明細")
    a, b, c, d = st.columns(4)
    a.metric("波動狀態", estimate.regime)
    b.metric("等權基準年化波動 σᵗᴮ", f"{estimate.benchmark_volatility:.2%}")
    c.metric("歷史中位數 cᵗ", f"{estimate.volatility_cutoff:.2%}" if estimate.volatility_cutoff is not None else "—")
    d.metric("OLS β（每期）", f"{estimate.calibration.beta_period:.6f}")
    st.caption(
        f"模型決策期 {estimate.as_of.date()}｜最後可用收盤 {estimate.last_price_date.date()}｜"
        f"訓練視窗 {model.training_periods} {'個月' if model.frequency == 'M' else '季'}｜"
        f"已結算校準 {estimate.calibration.periods} 期、"
        f"{estimate.calibration.observations} 筆｜{model.integration_mode}"
    )
    if not allocation.volatility_limit_met:
        st.warning(f"{allocation.message} 實際年化波動 {allocation.annual_volatility:.2%}。")
    elif allocation.status != "optimal":
        st.warning(allocation.message)
    signal = estimate.signals.reindex(estimate.covariance.index)
    views = estimate.calibration.views
    table = pd.DataFrame({
        "市場型預測（每期）": signal["market_prediction_period"],
        "基本面預測（每期）": signal["fundamental_prediction_period"],
        "市場型百分位": signal["S_market"], "基本面百分位": signal["S_fundamental"],
        "整合百分位": signal["S_integrated"], "整合 Z": signal["Z"],
        "Q（年化超額報酬）": views.Q, "Ω 對角線（年化變異數）": np.diag(views.omega),
        "市場先驗（年化超額）": estimate.prior, "μ BL（年化超額）": estimate.posterior,
        "最適權重": allocation.weights,
    })
    table.index.name = "標的"
    st.dataframe(table.style.format({
        "市場型預測（每期）": "{:.4%}", "基本面預測（每期）": "{:.4%}",
        "市場型百分位": "{:.2%}", "基本面百分位": "{:.2%}", "整合百分位": "{:.2%}",
        "整合 Z": "{:.3f}", "Q（年化超額報酬）": "{:.2%}",
        "Ω 對角線（年化變異數）": "{:.6f}", "市場先驗（年化超額）": "{:.2%}",
        "μ BL（年化超額）": "{:.2%}", "最適權重": "{:.2%}",
    }), width="stretch")
    st.caption(f"求解狀態 {allocation.status}｜高風險 {allocation.risky_weight:.2%}｜"
               f"防禦資產 {allocation.defensive_weight:.2%}｜年化波動 {allocation.annual_volatility:.2%}")



def show_backtest(result: BacktestResult, settings: dict[str, Any]) -> None:
    """呈現三策略的淨值、回撤和八項績效。"""
    import plotly.graph_objects as go

    normalized = pd.concat([
        pd.DataFrame(DEFAULT_INITIAL_CASH, index=[result.initial_date], columns=result.nav.columns), result.nav,
    ]) / DEFAULT_INITIAL_CASH
    drawdown = normalized / normalized.cummax() - 1
    frequency = "Q" if settings["frequency"] == "每季" else "M"
    requested_start = result.nav.index[-1] - pd.DateOffset(years=settings["years"])
    first_period = requested_start.to_period(frequency)
    if requested_start > first_period.start_time:
        first_period += 1
    if result.nav.index[0].to_period(frequency) > first_period:
        st.warning(
            f"部分標的的共同歷史不足以涵蓋指定的 {settings['years']} 年回測及模型暖機；"
            f"已從資料充足的 {result.nav.index[0].date()} 起回測。以下績效僅適用於實際期間。"
        )
    st.caption(
        f"期間 {result.nav.index[0].date()} 至 {result.nav.index[-1].date()}｜"
        f"{settings['frequency']}｜{settings['execution']}｜單邊 {settings['bps']:g} bps"
    )
    for title, data, tick in (("三策略累積淨值", normalized, ".2f"), ("Underwater Drawdown", drawdown, ".0%")):
        st.subheader(title)
        chart = go.Figure()
        for strategy in data.columns:
            chart.add_scatter(x=data.index, y=data[strategy], name=strategy, mode="lines",
                              line={"color": COLORS[strategy], "width": 2})
        chart.update_layout(template="plotly_white", height=350, hovermode="x unified",
                            margin={"l": 10, "r": 10, "t": 20, "b": 15},
                            legend={"orientation": "h", "y": 1.14})
        chart.update_yaxes(tickformat=tick)
        st.plotly_chart(chart, width="stretch", key=f"audit_{title}")
    st.subheader("績效與風險指標")
    formatted = result.metrics.rename(columns=METRIC_LABELS)
    formats = {value: ("{:,.2f}" if key == "total_transaction_cost" else
                       "{:.2f}" if key in ("sharpe", "sortino") else "{:.2%}")
               for key, value in METRIC_LABELS.items()}
    st.dataframe(formatted.style.format(formats, na_rep="—"), width="stretch")
    fallback = int(result.decisions["allocation_status"].eq("minimum_volatility").sum())
    if fallback:
        st.warning(f"{fallback} 筆決策使用最低波動備援，請檢視決策明細。")
    with st.expander("再平衡決策與備援狀態"):
        st.dataframe(result.decisions, hide_index=True, width="stretch")


def show_ledger(result: BacktestResult) -> None:
    """展示帳本，下載完整未篩選 CSV。"""
    st.subheader("交易帳本與合規稽核")
    choices = st.multiselect("策略篩選", list(result.nav.columns), default=list(result.nav.columns))
    shown = result.trades[result.trades["strategy"].isin(choices)]
    st.caption(f"顯示 {len(shown):,} / {len(result.trades):,} 筆。決策後下一交易日成交。")
    st.dataframe(shown, hide_index=True, width="stretch")
    st.download_button(
        "下載完整 CSV 帳本", result.trades.to_csv(index=False).encode("utf-8-sig"),
        "audit_trade_log.csv", "text/csv", on_click="ignore",
    )


def show_tau_chart(result: BacktestResult, settings: dict[str, Any]) -> None:
    """將既有壓測結果的 τ 網格轉為圖表。"""
    entry = st.session_state.get("stress_tau_result")
    if entry is None or entry[0] is not result or entry[1] != DEFAULT_TAU:
        return
    import plotly.graph_objects as go

    frame = entry[2]
    fig = go.Figure()
    fig.add_scatter(x=frame.index, y=frame["sharpe"], name="Sharpe", mode="lines+markers",
                    line={"color": "#4d71cf"})
    fig.add_scatter(x=frame.index, y=frame["max_drawdown"], name="最大回撤", mode="lines+markers",
                    line={"color": "#d88d5a"}, yaxis="y2")
    fig.update_layout(
        template="plotly_white", height=350, xaxis_title="τ",
        yaxis={"title": "Sharpe"}, yaxis2={"title": "最大回撤", "overlaying": "y",
                                          "side": "right", "tickformat": ".0%"},
        legend={"orientation": "h", "y": 1.15}, margin={"l": 10, "r": 10, "t": 20, "b": 15},
    )
    st.plotly_chart(fig, width="stretch", key="audit_tau_chart")


def render_audit_app() -> None:
    st.markdown("""
    <div class="audit-head"><h1>量化稽核與風控驗證</h1>
    <p>KYC 適合性 · ML 訊號 · 投組回測 · 壓力測試</p></div>
    """, unsafe_allow_html=True)
    settings = settings_sidebar()
    profiles = build_presets()
    if settings["preset"] == AUDIT_CLIENT_PROFILE_OPTION:
        profile = st.session_state["audit_client_profile"]
        completed_at = st.session_state.get("audit_client_profile_at")
        try:
            completed = pd.Timestamp(completed_at).tz_convert("Asia/Taipei") if completed_at else None
            time_label = completed.strftime("%Y-%m-%d %H:%M（台北）") if completed is not None else "未知"
        except (ValueError, TypeError, OverflowError):
            time_label = "未知"
        st.caption(f"畫像來源：使用者問卷｜完成時間：{time_label}｜僅保留於本次使用期間")
        st.info("使用現在的投資畫像模擬過往行情，不代表當時實際取得的投資建議或未來績效。")
        st.caption("僅帶入投資畫像；行情、標的池與其他回測條件以稽核端側欄設定為準。")
        st.caption("可直接到「② 歷史回測」執行回測，也可先估計當期訊號。")
    else:
        profile = profiles[settings["preset"]]
    show_profile(profile)
    model_summary = st.empty()
    model = engine_config(settings)
    tabs = st.tabs(("① ML 訊號與 BL 校準", "② 歷史回測", "③ 交易帳本", "④ 壓力測試與穩健性"))
    revision = st.session_state.get("audit_client_profile_revision") if settings["preset"] == AUDIT_CLIENT_PROFILE_OPTION else None
    key = (*tuple(settings.items()), ("profile_revision", revision))
    with tabs[0]:
        if st.button("估計當期訊號與配置", type="primary"):
            for state_key in ("audit_market", "audit_backtest", "stress_crisis_result",
                              "stress_tau_result", "audit_market_error"):
                st.session_state.pop(state_key, None)
            try:
                with st.spinner("讀取行情並計算樣本外訊號…"):
                    cutoff = latest_us_data_cutoff() if settings["source"] == YAHOO_SOURCE else None
                    snapshot = download_market_data(
                        settings["years"], settings["source"], settings["symbols"], cutoff,
                        require_open=settings["execution"] == "隔日開盤價", model=model,
                    )
                    data = {"close": snapshot.close, "open": snapshot.open, "volume": snapshot.volume,
                            "end": snapshot.cutoff, "source": snapshot.source, "updated_at": snapshot.updated_at}
                    estimate, allocation = latest_estimate(data, profile, model)
                st.session_state["audit_market"] = (key, data, estimate, allocation)
            except MarketDataError as error:
                st.session_state["audit_market_error"] = (key, str(error))
            except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                st.error(str(error))
        market = st.session_state.get("audit_market")
        issue = st.session_state.get("audit_market_error")
        if issue is not None and issue[0] == key:
            hint = "可在側邊欄切換至固定種子合成行情，再重新估計。" if settings["source"] == YAHOO_SOURCE else ""
            st.warning(f"{issue[1]} {hint}")
        elif market is not None and market[0] == key and "updated_at" in market[1]:
            _, data, estimate, allocation = market
            model_summary.caption(f"實際啟用模型　{' ＋ '.join(estimate.model_names)}")
            updated = pd.Timestamp(data["updated_at"]).tz_convert("Asia/Taipei")
            st.caption(f"行情來源 {data['source']}｜更新 {updated:%Y-%m-%d %H:%M}（台北）｜"
                       f"行情期間 {data['close'].index[0].date()} 至 {data['close'].index[-1].date()}")
            show_estimate(estimate, allocation, model)
        elif market is not None:
            st.info("設定已變更，請重新估計當期訊號。")
        else:
            st.info("先估計當期訊號，再執行回測與壓力測試。")

    market = st.session_state.get("audit_market")
    market = market if market is not None and market[0] == key and "updated_at" in market[1] else None
    with tabs[1]:
        if market is None:
            st.caption("可直接執行回測，系統會載入目前設定的行情。")
        if st.button("執行歷史回測", type="primary"):
            st.session_state.pop("audit_backtest", None)
            st.session_state.pop("stress_tau_result", None)
            try:
                with st.spinner("依每個決策日重新訓練並逐日計算交易…"):
                    if market is None:
                        cutoff = latest_us_data_cutoff() if settings["source"] == YAHOO_SOURCE else None
                        snapshot = download_market_data(
                            settings["years"], settings["source"], settings["symbols"], cutoff,
                            require_open=settings["execution"] == "隔日開盤價", model=model,
                        )
                        data = {"close": snapshot.close, "open": snapshot.open, "volume": snapshot.volume,
                                "end": snapshot.cutoff, "source": snapshot.source, "updated_at": snapshot.updated_at}
                    else:
                        data = market[1]
                    result = backtest(data, profile, settings)
                st.session_state["audit_backtest"] = (key, result)
            except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                st.error(str(error))
        entry = st.session_state.get("audit_backtest")
        if entry is not None and entry[0] == key:
            show_backtest(entry[1], settings)

    entry = st.session_state.get("audit_backtest")
    result = entry[1] if entry is not None and entry[0] == key else None
    with tabs[2]:
        if result is None:
            st.info("請先完成目前設定的回測。")
        else:
            show_ledger(result)

    with tabs[3]:
        if market is None:
            st.info("請先估計目前設定的當期訊號。")
        else:
            _, data, estimate, allocation = market

            def load_returns() -> pd.DataFrame:
                return data["close"].loc[:estimate.last_price_date, list(settings["symbols"])].pct_change(
                    fill_method=None,
                ).dropna().tail(TRADING_DAYS)

            def run_at_tau(tau: float) -> BacktestResult:
                return backtest(data, profile, settings, tau=tau)

            from stress_test_tab import render_stress_test_tab

            render_stress_test_tab(
                result, initial_cash=DEFAULT_INITIAL_CASH, risk_free_rate=DEFAULT_RISK_FREE_RATE, tau=DEFAULT_TAU,
                run_with_tau=run_at_tau if result is not None else None,
                current_weights=allocation.weights, load_asset_returns=load_returns,
                risky_assets=tuple(ticker for ticker in settings["symbols"] if asset_class(ticker) in RISKY_ASSET_CLASSES),
                max_volatility=profile.constraints.max_annual_volatility,
                as_of=estimate.last_price_date,
            )
            if result is not None:
                show_tau_chart(result, settings)
