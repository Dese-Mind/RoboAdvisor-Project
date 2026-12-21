"""Streamlit 壓測分頁。歷史接線範例請參考 docs/stress_test_integration.md。"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backtest_engine import BacktestResult
from stress_test_engine import (
    CrisisResult, RiskFreeRate, crisis_correlation_stress, parameter_plateau_check,
    regime_performance_breakdown, transaction_cost_multiplier_stress,
)


STRATEGY_COLORS = {"Benchmark": "#647C92", "KYC MVO": "#4A6CB7", "KYC ML-BL": "#067E78"}


def _crisis_card(result: CrisisResult) -> None:
    status = st.success if result.passed else st.warning
    status(
        f"{result.status}　壓力年化波動 {result.stressed_volatility:.1%}｜"
        f"KYC 波動上限 {result.max_volatility:.1%}"
    )
    categories = ["基準年化波動", "壓力年化波動", "VaR 95%", "CVaR 95%", "最大回撤 P95"]
    values = [result.base_volatility, result.stressed_volatility, result.var_95,
              result.cvar_95, result.drawdown_p95]
    col_one, col_two = st.columns([1, 1.1], vertical_alignment="center")
    with col_one:
        metrics = pd.DataFrame(
            {"指標": categories, "數值": values},
        ).style.format({"數值": "{:.2%}"})
        st.dataframe(metrics, hide_index=True, width="stretch")
    with col_two:
        radar = go.Figure(go.Scatterpolar(
            theta=categories + categories[:1], r=[max(0.0, v) for v in values + values[:1]],
            fill="toself", fillcolor="rgba(8, 145, 132, .20)", line={"color": "#067E78"},
            hovertemplate="%{theta} %{r:.1%}<extra></extra>",
        ))
        radar.update_layout(
            template="plotly_white", height=300, margin={"l": 54, "r": 54, "t": 28, "b": 25},
            polar={"radialaxis": {"tickformat": ".0%"}},
        )
        st.plotly_chart(radar, width="stretch", config={"displayModeBar": False}, key="stress_crisis")
    st.caption(
        f"危機期限 {result.horizon_days} 個交易日，{result.simulations:,} 條路徑。"
        "風險資產波動 ×1.8、相關 0.85，年化漂移 −35%。負值指標在雷達以 0 顯示，表格保留原值。"
    )


def render_stress_test_tab(
    backtest: BacktestResult | None, *, initial_cash: float, risk_free_rate: RiskFreeRate,
    tau: float,
    run_with_tau: Callable[[float], BacktestResult] | None = None,
    current_weights: pd.Series | None = None,
    load_asset_returns: Callable[[], pd.DataFrame] | None = None,
    risky_assets: Sequence[str] = (),
    max_volatility: float | None = None,
    as_of: pd.Timestamp | None = None,
) -> None:
    """渲染壓測分頁。危機與 τ 網格在按鈕觸發後運算。

    傳入當期 AI-BL 權重、同一估計日截斷的日簡單資產報酬載入函式，
    以及同一回測設定下只替換 τ 的回呼。資料不足的區塊會提示下一步。
    """
    if backtest is None:
        st.info("請先用目前設定完成歷史回測。")
    else:
        st.subheader("市場狀態績效")
        regime = regime_performance_breakdown(backtest, initial_cash=initial_cash, risk_free_rate=risk_free_rate)
        fig = px.bar(
            regime.reset_index(), x="regime", y="annual_return", color="strategy", barmode="group",
            color_discrete_map=STRATEGY_COLORS, labels={
                "regime": "市場狀態", "annual_return": "條件年化報酬", "strategy": "策略",
            }, hover_data={"days": True, "annual_return": ":.2%"},
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch", key="stress_regime")
        st.dataframe(regime.rename(columns={
            "days": "交易日數", "annual_return": "年化報酬", "annual_volatility": "年化波動",
            "sharpe": "Sharpe",
        }).style.format({"年化報酬": "{:.2%}", "年化波動": "{:.2%}", "Sharpe": "{:.2f}"}, na_rep="—"),
            width="stretch")
        st.caption("各狀態使用前一交易日已知資訊分類。視窗或門檻資料不足的日期不列入。")

        st.subheader("摩擦成本敏感度")
        costs = transaction_cost_multiplier_stress(backtest, initial_cash=initial_cash, risk_free_rate=risk_free_rate)
        st.dataframe(costs.style.format({"net_cagr": "{:.2%}", "net_sharpe": "{:.2f}"}, na_rep="—"),
                     width="stretch")
        st.caption("費率採單邊 bps。各情境沿用基準回測成交比例，排名 1 代表最佳。")

    st.subheader("危機相關性與波動跳升")
    if current_weights is None or load_asset_returns is None or max_volatility is None:
        st.info("請先用目前設定產生當期 AI-BL 配置。")
    else:
        key = (as_of, tuple(current_weights.items()), tuple(risky_assets), max_volatility)
        if st.button("模擬危機情境", key="stress_run_crisis"):
            try:
                with st.spinner("執行區塊抽樣…"):
                    returns = load_asset_returns()
                    crisis = crisis_correlation_stress(
                        returns, current_weights, risky_assets, max_volatility=max_volatility,
                    )
                    st.session_state["stress_crisis_result"] = (key, crisis)
            except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                st.error(str(error))
        entry = st.session_state.get("stress_crisis_result")
        if entry is not None and entry[0] == key:
            _crisis_card(entry[1])

    st.subheader("BL 參數鄰域 τ")
    if backtest is not None and run_with_tau is not None:
        if st.button("執行 τ 網格回測", key="stress_run_tau"):
            try:
                with st.spinner("比較四個 τ 下的歷史配置、交易與績效…"):
                    table = parameter_plateau_check(run_with_tau, baseline_tau=tau, baseline_result=backtest)
                    st.session_state["stress_tau_result"] = (backtest, tau, table)
            except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                st.error(str(error))
        entry = st.session_state.get("stress_tau_result")
        if entry is not None and entry[0] is backtest and entry[1] == tau:
            st.dataframe(entry[2].style.format({
                "sharpe": "{:.2f}", "max_drawdown": "{:.2%}", "sharpe_delta": "{:+.2f}",
                "drawdown_delta": "{:+.2%}", "reference_tau": "{:.2f}",
            }, na_rep="—"), width="stretch")
        st.caption("回撤差值為正代表較淺的回撤。以當前回測 τ 作比較基準。")

