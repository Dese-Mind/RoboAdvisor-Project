"""Client-facing robo-advisor. Keep this file alongside the three engine modules."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import html
import math
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from advisor import DISCLAIMER, OLLAMA_MODEL, OLLAMA_URL, AdvisorResult, explain, rule_advice
from client_records import (
    RECORD_FILENAME, AdviceRecord, KYCRecord, PersonalViews, Recommendation, delete_kyc_records,
    load_records, save_advice, save_kyc,
)
from config import (
    AUDIT_CLIENT_PROFILE_OPTION, DEFAULT_ASSETS, DEFAULT_INITIAL_CASH,
    DEFAULT_MONTHLY_TRAINING_PERIODS, MIN_MONTHLY_TRAINING_PERIODS, MAX_MONTHLY_TRAINING_PERIODS,
    DEFAULT_MIN_ORDER_VALUE_USD, DEFAULT_RISK_FREE_RATE, DEFAULT_BACKTEST_YEARS, DEFAULT_TRANSACTION_COST_RATE, TRADING_DAYS,
    DEFENSIVE_ASSET_CLASSES, RISKY_ASSET_CLASSES,
    KYC_RISK_LIMITS, KYC_VOLATILITY_CAPS, asset_class, parse_symbols, valid_symbols,
)
from execution_agent import AccountState, ExecutionError, OrderBasket, RoboExecutionAgent, assess_projected_risk
from kyc_wizard import render as render_kyc_wizard, restore_draft
from kyc_engine import (
    CGU_ENDPOINT, CGU_MODELS, GoalType, InvestorProfile, TrafficLight, build_investor_profile,
)
from ml_bl_engine import (
    SYNTHETIC_SOURCE, YAHOO_SOURCE, EngineConfig, LiveQuotes, MarketDataError, MarketSnapshot,
    download_live_quotes, download_market_snapshot, estimate_allocation, latest_us_data_cutoff, market_snapshot,
    required_history_months,
)

COLORS = ["#177e75", "#6d92bd", "#e4b86d", "#9e9bcf", "#e68a72", "#7eae91", "#c9a8b2"]
DATA_DIR = Path(os.getenv("ROBO_ACCOUNT_DIR") or Path(__file__).resolve().parent / "client_account").expanduser().resolve()
RECORD_PATH = DATA_DIR / RECORD_FILENAME
ADVICE_TAB = "② 您的投資建議"
GOAL_OPTIONS = {
    "退休規劃": GoalType.RETIREMENT,
    "購屋頭期款": GoalType.HOME,
    "資產穩健增值": GoalType.GROWTH,
    "子女教育金": GoalType.EDUCATION,
    "緊急預備金": GoalType.EMERGENCY,
    "其他（自行輸入）": GoalType.OTHER,
}


def _restore_questionnaire_inputs(kyc: KYCRecord) -> None:
    profile, finances = kyc.profile, kyc.finances
    goal = profile.goal_inputs
    background = profile.personal_background
    amounts = {
        "income": finances.annual_income, "expenses": finances.monthly_expenses,
        "cash_needed": finances.cash_needed_12m, "liquid": finances.liquid_assets,
        "property": finances.real_estate, "debt": finances.total_debt,
    }
    if goal is not None:
        amounts.update(target=goal.target_amount, principal=goal.investable_principal,
                       contribution=goal.monthly_contribution)
        st.session_state["client_v4_goal"] = next(label for label, kind in GOAL_OPTIONS.items() if kind == goal.goal)
        st.session_state["client_v4_goal_text"] = goal.goal_description
        st.session_state["client_kyc_horizon"] = max(0.1, goal.horizon_years)
    if background is not None:
        st.session_state["client_kyc_age"] = background.age
        st.session_state["client_kyc_income_stability"] = background.income_stability
        st.session_state["client_kyc_dependents"] = background.dependents
        st.session_state["client_kyc_experience"] = background.investment_experience
        st.session_state["client_kyc_contribution_method"] = background.contribution_method
    for name, amount in amounts.items():
        st.session_state[f"client_v3_{name}"] = amount / 10_000
    for name, answer in (kyc.choices | kyc.open_answers).items():
        st.session_state[f"client_v3_{name}"] = answer
    st.session_state["client_v4_debt_labels"] = list(finances.debt_labels)
    st.session_state["client_v4_debt_notes"] = finances.debt_notes
    st.session_state["client_v3_use_cgu"] = kyc.use_cgu
    restore_draft(kyc, GOAL_OPTIONS)
    st.session_state["kyc_wizard_step"] = 1
    st.session_state["client_wizard_closed"] = True
    st.session_state.pop("client_advisor_result", None)


def restore_client_records() -> None:
    try:
        kyc, advice = load_records(RECORD_PATH)
    except (OSError, ValueError) as error:
        st.session_state["client_restore_error"] = str(error)
        return
    st.session_state["client_kyc_record"] = kyc
    st.session_state["client_investor_profile"] = kyc.profile
    st.session_state["client_profile_completed_at"] = kyc.saved_at
    st.session_state["client_financial_inputs"] = kyc.finances
    st.session_state["client_kyc_cgu_connection_status"] = (kyc.profile.cgu_status, kyc.profile.diagnostic_note)
    _restore_questionnaire_inputs(kyc)
    for key in ("client_basket", "client_recommendation", "client_archived_recommendation", "client_last_quotes",
                "client_quote_error", "client_market_error"):
        st.session_state.pop(key, None)
    if advice is not None:
        st.session_state["client_assets"] = advice.symbols
        st.session_state["client_ai_enabled"] = advice.recommendation["ai_enabled"]
        st.session_state["client_market_source"] = advice.recommendation["market_source"]
        st.session_state["client_training_months"] = advice.recommendation.get(
            "training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS,
        )
        st.session_state["client_view_symbols"] = [row[0] for row in (advice.personal_view or ())]
        for ticker, excess, confidence in advice.personal_view or ():
            st.session_state[f"client_view_return_{ticker}"] = round(excess * 100, 2)
            st.session_state[f"client_view_confidence_{ticker}"] = round(confidence * 100, 2)
        # Show the saved result, but require current settings and fresh prices for execution.
        st.session_state["client_archived_recommendation"] = advice
        st.session_state["client_steps"] = ADVICE_TAB
    else:
        st.session_state["client_steps"] = "① 財務健檢"
    st.session_state.pop("client_restore_error", None)
    st.session_state["client_restore_success"] = True


def clear_client_session(*, all_personal: bool) -> None:
    """Discard personal inputs and derived data while retaining navigation and settings."""
    exact = {"kyc_wizard_step", "audit_market", "audit_backtest", "audit_market_error",
             "stress_crisis_result", "stress_tau_result", "audit_profile_selection"}
    account_keys = {"client_basket", "client_account_state", "client_account_history",
                    "client_account_history_error", "client_account_recommendation_key",
                    "client_receipts", "client_last_quotes", "client_quote_error"}
    for key in list(st.session_state):
        if (all_personal and (key.startswith(("client_", "_client_wizard_", "audit_client_profile")) or key in exact)
                or not all_personal and key in account_keys):
            del st.session_state[key]


def privacy_controls() -> None:
    """Offer explicit, scoped local deletion and explain external data flows."""
    with st.expander("隱私與本機資料", expanded=False):
        st.write(f"本機資料目錄：{DATA_DIR}")
        st.caption("健檢與配置儲存在 client_advice.json；本機模擬帳戶與交易紀錄另外儲存。"
                   "刪除不會移除已下載的檔案、備份或雲端服務上的資料。")
        st.write("只有勾選允許雲端診斷且提供金鑰時，開放題與雷達分數可能傳送給雲端服務；"
                 "顧問解說會傳送目標報酬、預備金月數、行為摘要及再平衡門檻。"
                 "本機 Ollama 只接收摘要。Yahoo Finance 收到查詢標的與期間；"
                 "使用 Alpaca Paper 時，帳戶查詢與委託會傳送給 Alpaca。")
        st.warning("刪除後無法復原。若其他視窗仍開啟並儲存資料，紀錄可能再次出現。")
        scope = st.selectbox("選擇要刪除的本機資料", (
            "僅健檢與配置紀錄", "僅本機模擬帳戶與交易紀錄", "以上兩類全部刪除",
        ), key="privacy_delete_scope")
        confirmed = st.checkbox("我了解所選資料會永久刪除", key=f"privacy_delete_confirm_{scope}")
        if st.button("刪除所選本機資料", key="privacy_delete_button", disabled=not confirmed):
            try:
                if scope != "僅本機模擬帳戶與交易紀錄":
                    delete_kyc_records(RECORD_PATH)
                if scope != "僅健檢與配置紀錄":
                    RoboExecutionAgent("local", data_dir=DATA_DIR).delete_local_data()
                clear_client_session(all_personal=scope != "僅本機模擬帳戶與交易紀錄")
                st.session_state["privacy_reset_confirmation"] = scope
                st.session_state["privacy_deleted"] = True
                st.rerun()
            except (OSError, ValueError, ExecutionError) as error:
                st.error(f"刪除未完全完成，部分所選檔案可能已刪除：{error}；請檢查本機資料目錄。")


def plot_radar(scores: dict[str, float]) -> go.Figure:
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

def reset_cgu_connection_status() -> None:
    """側欄設定改動後，下一次提交會取得對應的連線結果。"""
    st.session_state.pop("client_kyc_cgu_connection_status", None)
    st.session_state.pop("client_advisor_result", None)


def transfer_profile_to_audit(profile: InvestorProfile) -> None:
    """Copy the completed profile into this session and invalidate older audit results."""
    st.session_state["audit_client_profile"] = deepcopy(replace(
        profile, feedback={}, diagnostic_note="", llm_raw_error=None, personal_background=None,
        goal_inputs=None, debt_labels=(), debt_notes="",
    ))
    st.session_state["audit_client_profile_at"] = st.session_state.get("client_profile_completed_at")
    st.session_state["audit_client_profile_revision"] = uuid4().hex
    st.session_state["audit_profile_selection"] = AUDIT_CLIENT_PROFILE_OPTION
    for key in ("audit_market", "audit_backtest", "audit_market_error", "stress_crisis_result", "stress_tau_result"):
        st.session_state.pop(key, None)
    st.session_state["app_page"] = "audit"


def render_kyc(cgu_url: str, cgu_model: str, cgu_api_key: str,
               ollama_url: str, ollama_model: str, allow_ollama: bool) -> InvestorProfile | None:
    """Guide the questionnaire and preserve the existing KYC calculation."""
    profile: InvestorProfile | None = st.session_state.get("client_investor_profile")
    if profile is not None and st.session_state.get("client_wizard_closed", False):
        if st.button("重新填寫問卷", key="client_edit_kyc"):
            st.session_state["client_wizard_closed"] = False
            st.session_state["kyc_wizard_step"] = 1
            st.rerun()
    else:
        if st.session_state.get("client_steps", "① 財務健檢") != "① 財務健檢":
            return None
        completed = render_kyc_wizard(GOAL_OPTIONS)
        if completed is not None:
            goal, finances, background, choices, open_answers, use_cgu = completed
            try:
                with st.spinner("正在計算風險畫像與顧問解說…"):
                    new_profile = build_investor_profile(
                        goal, finances, choices, open_answers, background=background,
                        api_key=cgu_api_key, model=cgu_model, api_url=cgu_url, use_cgu=use_cgu,
                        timeout=8.0,
                    )
                    advisor = explain(new_profile, api_key=cgu_api_key, api_url=cgu_url,
                                      cloud_model=cgu_model, allow_cloud=use_cgu,
                                      ollama_url=ollama_url, ollama_model=ollama_model,
                                      allow_ollama=allow_ollama)
                for key in ("client_kyc_record", "client_recommendation", "client_archived_recommendation",
                            "client_basket", "client_last_quotes", "client_quote_error", "client_market_error"):
                    st.session_state.pop(key, None)
                profile = new_profile
                st.session_state["client_investor_profile"] = profile
                st.session_state["client_profile_completed_at"] = datetime.now(timezone.utc).isoformat()
                st.session_state["client_financial_inputs"] = finances
                st.session_state["client_kyc_cgu_connection_status"] = (profile.cgu_status, profile.diagnostic_note)
                st.session_state["client_advisor_result"] = advisor
                st.session_state["client_wizard_closed"] = True
                try:
                    st.session_state["client_kyc_record"] = save_kyc(
                        RECORD_PATH, profile, finances, choices, open_answers, use_cgu,
                    )
                    st.session_state["client_profile_completed_at"] = st.session_state["client_kyc_record"].saved_at
                except (OSError, ValueError) as error:
                    st.warning(f"健檢已完成，但無法儲存到本機。{error}")
                else:
                    st.rerun()
            except ValueError as error:
                st.warning(str(error))
        else:
            return None
    if profile is None:
        st.info("完成問卷後，即可查看您的投資建議。")
        return None

    light_labels = {TrafficLight.RED: "紅燈", TrafficLight.YELLOW: "黃燈", TrafficLight.GREEN: "綠燈"}
    level_labels = {"Low": "低", "Moderate": "中", "High": "高"}
    level_colors = {"Low": "low", "Moderate": "moderate", "High": "high"}
    limits = profile.constraints
    st.subheader("風險畫像")
    st.markdown(
        f'<div class="profile-summary"><span class="light light-{profile.traffic_light.value.lower()}">'
        f'{light_labels[profile.traffic_light]}</span> '
        f'<span>投資計畫將依您的財務狀況調整</span></div>',
        unsafe_allow_html=True,
    )
    def go_to_advice() -> None:
        st.session_state["client_steps"] = ADVICE_TAB

    next_step, audit_step = st.columns([1, 1])
    with next_step:
        st.button("下一步｜產生投資建議 →", type="primary", key="client_to_advice",
                  on_click=go_to_advice, width="stretch")
    with audit_step:
        st.button(
            "將投資畫像帶入稽核端", key="client_transfer_to_audit", width="stretch",
            on_click=transfer_profile_to_audit, args=(profile,),
            help="僅在目前使用期間傳遞投資畫像，不傳遞問卷原始答案或帳戶資料。",
        )

    need_notes = {
        "cashflow_funded": "最後一筆月投入已涵蓋目標。",
        "unfunded": "目前投入條件無法靠複利達標。",
        "below_numeric_range": "所需報酬低於可表示範圍。",
        "above_numeric_range": "所需報酬高於可表示範圍。",
    }
    ability = profile.risk_ability
    goal_summary = {
        "Low": "目前目標需求相對較低。",
        "Moderate": "目標需要穩定投入與檢視。",
        "High": "目標需求較高，請檢查期限與投入。",
    }
    ability_summary = {
        "Low": "優先整理現金流與預備金。",
        "Moderate": "保留預備金並定期檢視財務。",
        "High": "仍需依財務變化調整配置。",
    }
    weakest_axis = min(profile.radar_scores, key=profile.radar_scores.__getitem__)
    diagnostics = (
        ("需求", "您的投資目標", profile.risk_need.level.value, level_labels[profile.risk_need.level.value], goal_summary[profile.risk_need.level.value], "teal"),
        ("能力", "客觀財務能力", ability.level.value, level_labels[ability.level.value], ability_summary[ability.level.value], "blue"),
        ("行為", "行為容忍度", profile.behavioral_level.value, level_labels[profile.behavioral_level.value], f"可優先留意{weakest_axis}。", "violet"),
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
    radar_col, feedback_col = st.columns([1, 1.6], gap="large", vertical_alignment="center")
    with radar_col:
        st.markdown("##### 行為構面")
        st.plotly_chart(plot_radar(profile.radar_scores), width="stretch", config={"displayModeBar": False})
        if not profile.q12_observed:
            st.caption("Q12 缺乏可用的熊市行為紀錄。")
    with feedback_col:
        current_advisor: AdvisorResult | None = st.session_state.get("client_advisor_result")
        source_label = {"cgu_llm": "雲端補充診斷", "local_rules": "本機規則", "mcq_only": "結構化問卷"}
        st.caption(f"問卷補充診斷：{source_label.get(profile.diagnostic_source, '本機規則')}")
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
            body = ("可依財務能力調整目標、期限或投入。" if "goal_adjustment" in profile.feedback
                    else "目前目標與風險能力相容。") if key == "goal_adjustment" else profile.feedback.get(key)
            if not body:
                body = "目前目標所需報酬與風險能力相容。" if key == "goal_adjustment" else "目前沒有可顯示的資料。"
            cards.append(
                f'<article class="insight-card {color}"><div class="insight-label">'
                f'<span class="insight-icon">{icon}</span>{label}</div>'
                f'<div class="insight-body">{html.escape(body)}</div></article>'
            )
        st.markdown('<div class="insight-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    st.markdown("##### 智慧顧問解說")
    st.caption(f"目前引擎：{current_advisor.engine if current_advisor else '離線規則式顧問'}")
    for item in rule_advice(profile):
        st.write(f"• {item}")
    if current_advisor is not None and current_advisor.extra:
        with st.expander("查看模型補充說明", expanded=False):
            st.caption("模型文字僅供參考，可能有誤；不會更動問卷分數或配置。")
            st.write(current_advisor.extra)

    with st.expander("進階資料：完整財務計算明細與風控推導依據", expanded=False):
        record: KYCRecord | None = st.session_state.get("client_kyc_record")
        if record is not None:
            saved_time = pd.Timestamp(record.saved_at).tz_convert("Asia/Taipei")
            st.caption(f"本機健檢紀錄儲存於 {saved_time:%Y-%m-%d %H:%M}（台北）。")
        goal = profile.goal_inputs
        finances = st.session_state.get("client_financial_inputs")
        st.subheader("財務目標與缺口")
        if goal is not None:
            months = round(goal.horizon_years * 12)
            gap = max(0, goal.target_amount - goal.investable_principal - goal.monthly_contribution * months)
            st.dataframe(pd.DataFrame([
                ("投資目的", goal.goal_description if goal.goal is GoalType.OTHER else goal.goal.value),
                ("目標期限", f"{goal.horizon_years:.2f} 年（{months} 個月）"),
                ("單筆本金", f"NT$ {goal.investable_principal:,.0f}"),
                ("每月投入", f"NT$ {goal.monthly_contribution:,.0f}"),
                ("目標金額", f"NT$ {goal.target_amount:,.0f}"),
                ("未計投資報酬的目標缺口", f"NT$ {gap:,.0f}"),
                ("所需有效年化報酬", f"{profile.risk_need.required_ror:.2%}" if profile.risk_need.required_ror is not None else need_notes[profile.risk_need.status]),
            ], columns=["項目", "數值"]), hide_index=True, width="stretch")
            st.caption("缺口＝目標金額－本金－每月投入×月數（最低為零），未計投資報酬。所需年化報酬依每月月底投入及複利終值反推，非保證報酬。")
        else:
            st.info("目前畫像未保存目標輸入，請重新填寫問卷。")
        st.subheader("客觀財務能力")
        percent = lambda value: "—" if value is None else f"{value:.1%}"
        month_text = lambda value: "—" if value is None else f"{value:.1f} 個月"
        if finances is not None:
            st.dataframe(pd.DataFrame([
                ("稅後年收入", f"NT$ {finances.annual_income:,.0f}"),
                ("流動資產", f"NT$ {finances.liquid_assets:,.0f}"),
                ("不動產市值", f"NT$ {finances.real_estate:,.0f}"),
                ("總負債餘額", f"NT$ {finances.total_debt:,.0f}"),
                ("每月支出（含例行還款）", f"NT$ {finances.monthly_expenses:,.0f}"),
                ("一年內大額現金需求", f"NT$ {finances.cash_needed_12m:,.0f}"),
                ("緊急預備金", month_text(ability.emergency_months)),
                ("扣除近期用款後預備金", month_text(ability.emergency_months_after_cash_need)),
                ("儲蓄率", percent(ability.savings_rate)),
                ("負債／年收入", percent(ability.debt_to_income)),
                ("負債／資產", percent(ability.debt_to_assets)),
            ], columns=["項目", "數值"]), hide_index=True, width="stretch")
        else:
            st.info("目前畫像未保存財務輸入，請重新填寫問卷。")
        st.caption(f"財務能力分數 {ability.score:.1f}／100；收入穩定度調整 {ability.income_stability_adjustment:+.1f}，家庭撫養調整 {ability.dependents_adjustment:+.1f}。")
        st.subheader("行為分數與五構面")
        st.dataframe(pd.DataFrame([
            ("結構化問卷加權原始分數", f"{profile.behavioral_score_raw:.1f}"),
            ("開放題整體調整", f"{profile.llm_score_adjustment:+.1f}"),
            ("修正後行為分數（限制於 0–100）", f"{profile.behavioral_score:.1f}"),
            ("綜合風險分數", f"{profile.risk_score:.1f}"),
        ], columns=["項目", "分數"]), hide_index=True, width="stretch")
        adjustment_direction = "調降" if profile.llm_score_adjustment < 0 else "調升" if profile.llm_score_adjustment > 0 else "未調整"
        diagnostic_note = profile.diagnostic_note.replace("CGU", "雲端顧問")
        st.caption(f"{adjustment_direction}原因：{diagnostic_note} {profile.feedback.get('behavioral_alert', '')} 開放題僅調整整體行為分數；五構面問卷分數不變，補充估計另列。")
        advice = {
            "獨立判斷力": "先查證資料，再決定是否跟進。",
            "損失承受力": "預先訂好可承受回撤與應對方式。",
            "抗焦慮沉著": "在情緒平穩時確認調整條件。",
            "紀律自制力": "設定固定檢視與投入計畫。",
            "適度自信度": "以基準與風險複核判斷。",
        }
        radar_rows = []
        for axis, suggestion in advice.items():
            score = profile.radar_scores[axis]
            supplemental = profile.open_response_radar_scores
            radar_rows.append({"構面": axis, "問卷分數": f"{score:.1f}",
                               "開放題補充估計": f"{supplemental[axis]:.1f}" if supplemental is not None else "—",
                               "等級": "低" if score < 40 else "中" if score < 70 else "高", "行動建議": suggestion})
        st.dataframe(pd.DataFrame(radar_rows), hide_index=True, width="stretch")
        st.subheader("風控限制與推導依據")
        st.write(f"目標需求：{level_labels[profile.risk_need.level.value]}；客觀能力：{level_labels[ability.level.value]}；行為容忍度：{level_labels[profile.behavioral_level.value]}。系統依三者及財務條件判斷燈號，再套用對應限制。")
        st.dataframe(pd.DataFrame([
            ("高風險上限", f"{limits.max_risky_weight:.0%}"),
            ("防禦下限", f"{limits.min_defensive_weight:.0%}"),
            ("年化波動上限", f"{limits.max_annual_volatility:.1%}"),
            ("再平衡帶", f"±{limits.rebalance_band * 100:.0f} 個百分點"),
        ], columns=["限制", "數值"]), hide_index=True, width="stretch")
        limits_by_light = [KYC_RISK_LIMITS[light.value] for light in TrafficLight]
        risky_caps = "／".join(f"{row.max_risky_weight:.0%}" for row in limits_by_light)
        defensive_floors = "／".join(f"{row.min_defensive_weight:.0%}" for row in limits_by_light)
        bands = "／".join(f"{row.rebalance_band * 100:.0f}" for row in limits_by_light)
        st.caption(
            f"紅／黃／綠燈分別套用 {risky_caps} 高風險上限、{defensive_floors} 防禦下限與 ±{bands} 個百分點再平衡帶。"
            f"波動上限依能力級別決定；紅燈採 {KYC_VOLATILITY_CAPS['Low']:.0%}，其他情況再考量背景扣分。"
        )
        for reason in profile.reasons:
            st.write(f"• {reason}")
        if profile.feedback.get("goal_adjustment"):
            st.write(profile.feedback["goal_adjustment"])

    if profile.llm_raw_error:
        with st.expander("AI 診斷錯誤詳情"):
            st.code(profile.llm_raw_error.replace("CGU", "雲端顧問"))

    return profile



@st.cache_data(ttl=3600, show_spinner=False)
def download_history(
    symbols: tuple[str, ...], cutoff: pd.Timestamp, source: str = YAHOO_SOURCE,
    training_periods: int = DEFAULT_MONTHLY_TRAINING_PERIODS,
) -> MarketSnapshot:
    """Download adjusted daily history through the most recent completed US session."""
    if source == SYNTHETIC_SOURCE:
        from backtest_engine import _offline_data

        close, opens, volume = _offline_data()
        missing = [symbol for symbol in symbols if symbol not in close.columns]
        if missing:
            raise MarketDataError("離線合成行情不含：" + "、".join(missing) + "。請改用預設標的池。")
        return market_snapshot(close, opens, volume, symbols, close.index[-1], source, require_open=False)
    start = cutoff - pd.DateOffset(months=required_history_months(EngineConfig(training_periods=training_periods)))
    return download_market_snapshot(symbols, start, cutoff, warmup_before=cutoff)


def calculate_recommendation(
    symbols: tuple[str, ...], profile: InvestorProfile, ai_enabled: bool,
    view: PersonalViews | None, *, cutoff: pd.Timestamp, source: str = YAHOO_SOURCE,
    training_periods: int = DEFAULT_MONTHLY_TRAINING_PERIODS,
) -> Recommendation:
    """Estimate the personal allocation and baseline using the same market model."""
    model = EngineConfig(training_periods=training_periods)
    snapshot = download_history(symbols, cutoff, source, training_periods)
    market, allocation = estimate_allocation(
        snapshot.close, profile, volume=snapshot.volume, as_of=snapshot.cutoff, config=model,
        use_ml=ai_enabled, personal_view=view,
    )
    if (allocation.weights is None or allocation.annual_expected_excess_return is None
            or allocation.annual_volatility is None):
        raise ValueError(f"目前標的組合無法滿足您的投資限制。{allocation.message}")
    baseline = market.market_weights
    metrics = {
        "您的投資組合": {
            "預期年化報酬": allocation.annual_expected_excess_return + DEFAULT_RISK_FREE_RATE,
            "預估年化波動": allocation.annual_volatility,
        },
        "一般參考配置": {
            "預期年化報酬": float(baseline @ market.prior) + DEFAULT_RISK_FREE_RATE,
            "預估年化波動": math.sqrt(max(0.0, float(baseline @ market.covariance @ baseline))),
        },
    }
    recommendation = {
        "weights": allocation.weights.to_dict(), "metrics": metrics, "regime": market.regime,
        "as_of": market.last_price_date.isoformat(), "fallback": allocation.message if allocation.status != "optimal" else "",
        "volatility_met": allocation.volatility_limit_met, "ai_enabled": ai_enabled, "model_names": market.model_names,
        "market_source": snapshot.source, "market_updated_at": snapshot.updated_at,
        "market_last_observation": snapshot.close.index[-1].isoformat(),
        "training_periods": training_periods,
    }
    if ai_enabled:
        recommendation["signal_percentiles"] = market.signals["S_integrated"].to_dict()
    return recommendation



def sidebar() -> tuple[bool, str, str, str, str, str, bool]:
    """Render optional market and advisor settings without account controls."""
    with st.sidebar:
        st.markdown("### 您的投資設定")
        ai_enabled = st.toggle("AI 市場觀點", value=True, key="client_ai_enabled")
        with st.expander("🤖 AI 顧問設定", expanded=False):
            st.caption("有金鑰且同意傳送時先使用雲端；否則嘗試本機模型，最後使用離線規則。")
            st.caption("雲端僅在問卷勾選同意後啟用：可能傳送開放題、雷達分數，及目標報酬、"
                       "預備金月數、行為與再平衡摘要。請勿在開放題輸入姓名、帳號等個資。")
            cgu_url = st.text_input("雲端 API 位址", value=CGU_ENDPOINT, on_change=reset_cgu_connection_status)
            cgu_model = st.selectbox("雲端模型名稱", CGU_MODELS, on_change=reset_cgu_connection_status)
            cgu_key = st.text_input("雲端 API Key", value=os.getenv("CGU_API_KEY", ""), type="password",
                                    on_change=reset_cgu_connection_status).strip()
            allow_ollama = st.checkbox("允許使用本機 Ollama 顧問", value=True, on_change=reset_cgu_connection_status,
                                       help="僅傳送摘要至本機迴圈位址；不會變更問卷評分。")
            ollama_url = st.text_input("本機 Ollama 位址", value=OLLAMA_URL, on_change=reset_cgu_connection_status)
            ollama_model = st.text_input("本機模型名稱", value=OLLAMA_MODEL, on_change=reset_cgu_connection_status)
            st.caption("設定變更後，請重新提交問卷以更新顧問結果。")
    return ai_enabled, cgu_url, cgu_model, cgu_key, ollama_url, ollama_model, allow_ollama


def account_settings() -> RoboExecutionAgent:
    """Show account controls only after a current recommendation is available."""
    st.subheader("選擇執行帳戶")
    st.caption("美股模擬帳戶以美元計價。")
    modes = ("本機模擬帳戶 (Local Paper)", "Alpaca 美股模擬 API")
    st.session_state.setdefault("client_account_mode", modes[1] if st.query_params.get("client_account_mode") == "alpaca" else modes[0])
    # Copy the durable session value into the widget: Streamlit may discard widgets
    # while this section is gated or the user is on another page.
    st.session_state["client_account_mode_widget"] = st.session_state["client_account_mode"]

    def save_mode() -> None:
        st.session_state["client_account_mode"] = st.session_state["client_account_mode_widget"]
        st.query_params["client_account_mode"] = "local" if st.session_state["client_account_mode"] == modes[0] else "alpaca"

    mode = st.selectbox("執行帳戶模式", modes, key="client_account_mode_widget", on_change=save_mode)
    is_local = mode == modes[0]
    api_key, api_secret = "", ""
    if not is_local:
        api_key = st.text_input("Alpaca API Key", value=os.getenv("APCA_API_KEY_ID", ""), type="password", key="client_alpaca_key")
        api_secret = st.text_input("Alpaca Secret", value=os.getenv("APCA_API_SECRET_KEY", ""), type="password", key="client_alpaca_secret")
    agent = RoboExecutionAgent("local" if is_local else "alpaca", data_dir=DATA_DIR,
                               api_key=api_key if not is_local else None, api_secret=api_secret if not is_local else None)
    credentials = hashlib.sha256((api_key + "\0" + api_secret).encode()).hexdigest()
    account_key = ("local",) if is_local else ("alpaca", credentials)
    if st.session_state.get("client_account_key") != account_key:
        for key in ("client_basket", "client_receipts", "client_last_quotes", "client_quote_error",
                    "client_account_state", "client_account_history", "client_account_history_error"):
            st.session_state.pop(key, None)
        st.session_state["client_account_key"] = account_key

    if is_local:
        with st.expander("💳 本機帳戶資金", expanded=False):
            initial = st.number_input("初始本金（美元）", min_value=0.0, value=DEFAULT_INITIAL_CASH, step=10000.0)
            if st.button("設定／重置本金", width="stretch"):
                try:
                    agent.reset_account(initial)
                    for key in ("client_basket", "client_account_state", "client_last_quotes", "client_account_history", "client_account_history_error", "client_receipts"):
                        st.session_state.pop(key, None)
                    st.success("本機帳戶資金已設定。")
                except (ExecutionError, OSError, ValueError) as error:
                    st.error(str(error))
            st.caption("重置會清空目前持倉並設定新本金；既有交易紀錄仍會保留。")
            deposit = st.number_input("追加金額（美元）", min_value=0.0, value=1000.0, step=100.0)
            if st.button("追加資金", width="stretch"):
                try:
                    agent.deposit_cash(deposit)
                    for key in ("client_basket", "client_account_state", "client_last_quotes", "client_account_history", "client_account_history_error"):
                        st.session_state.pop(key, None)
                    st.success("已加入本機帳戶。")
                except (ExecutionError, OSError, ValueError) as error:
                    st.error(str(error))
    return agent


def show_research_summary(
    result: Recommendation, profile: InvestorProfile, view: PersonalViews | None,
) -> None:
    """Optional simulations bound to the exact recommendation shown in this session."""
    can_backtest = True
    if view is not None or not result["ai_enabled"]:
        st.info("歷史回測使用 AI 配置策略，未納入目前的個人市場看法；結果可能與目前建議不同。")

    symbols = tuple(result["weights"])
    # Results from another profile, quote snapshot or recommendation must never be reused.
    key = (
        st.session_state.get("client_profile_completed_at"), tuple(result["weights"].items()),
        result["as_of"], result["market_source"], result["market_updated_at"],
        result["ai_enabled"], tuple(result["model_names"]), result.get("training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS), view,
    )
    cutoff = pd.Timestamp(result["market_last_observation"])
    left, right = st.columns(2)
    with left:
        if st.button("查看歷史回測摘要", key="client_run_research_backtest", disabled=not can_backtest,
                     width="stretch"):
            st.session_state.pop("client_research_backtest", None)
            try:
                from app_audit import backtest, download_market_data

                with st.spinner("正在逐期模擬歷史配置，可能需要數分鐘…"):
                    snapshot = download_market_data(
                        DEFAULT_BACKTEST_YEARS, result["market_source"], symbols, cutoff, require_open=False,
                        model=EngineConfig(training_periods=result.get("training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS)),
                    )
                    end = min(snapshot.close.index[-1], cutoff)
                    data = {"close": snapshot.close.loc[:end], "open": snapshot.open.loc[:end],
                            "volume": snapshot.volume.loc[:end], "end": end}
                    settings = {"years": DEFAULT_BACKTEST_YEARS, "frequency": "每月", "execution": "收盤價",
                                "bps": DEFAULT_TRANSACTION_COST_RATE * 10_000, "mode": "regime",
                                "training_periods": result.get("training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS)}
                    tested = backtest(data, profile, settings)
                st.session_state["client_research_backtest"] = (key, tested, snapshot.source, snapshot.updated_at)
            except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                st.warning(f"無法完成歷史回測：{error}")
    with right:
        if st.button("查看危機情境模擬", key="client_run_research_stress", width="stretch"):
            st.session_state.pop("client_research_stress", None)
            try:
                from stress_test_engine import crisis_correlation_stress

                with st.spinner("正在模擬危機情境…"):
                    snapshot = download_history(symbols, cutoff, result["market_source"],
                                                result.get("training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS))
                    returns = snapshot.close.loc[:cutoff, list(symbols)].pct_change(fill_method=None).dropna().tail(TRADING_DAYS)
                    risky = [symbol for symbol in symbols if asset_class(symbol) in RISKY_ASSET_CLASSES]
                    stress = crisis_correlation_stress(
                        returns, pd.Series(result["weights"]), risky,
                        max_volatility=profile.constraints.max_annual_volatility,
                    )
                st.session_state["client_research_stress"] = (key, stress, snapshot.source, snapshot.updated_at,
                                                               returns.index[-1])
            except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                st.warning(f"無法完成危機情境模擬：{error}")

    test_entry = st.session_state.get("client_research_backtest")
    if can_backtest and test_entry is not None and test_entry[0] == key:
        _, tested, source, updated = test_entry
        metrics = tested.metrics.loc["KYC ML-BL"]
        trades = tested.trades[tested.trades["strategy"] == "KYC ML-BL"]
        st.markdown("##### AI 配置歷史回測摘要")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("累積報酬", f"{metrics['total_return']:+.1%}")
        c2.metric("最大跌幅", f"{metrics['max_drawdown']:.1%}")
        c3.metric("模擬成交筆數", f"{len(trades):,}")
        c4.metric("模擬交易成本", f"${metrics['total_transaction_cost']:,.2f}")
        updated_at = pd.Timestamp(updated).tz_convert("Asia/Taipei")
        st.caption(
            f"{tested.initial_date.date()} 至 {tested.nav.index[-1].date()}｜{source}｜"
            f"讀取於 {updated_at:%Y-%m-%d %H:%M}（台北）｜模擬本金 US$ {DEFAULT_INITIAL_CASH:,.0f}｜"
            f"每月檢視、下一交易日收盤成交、單邊成本 {DEFAULT_TRANSACTION_COST_RATE:.2%}。"
        )
        st.caption("回測使用目前問卷畫像逐期重新計算配置，與把今日建議權重固定套用歷史行情不同；"
                   "本次模擬成本不含稅費、匯差及所有真實交易摩擦。")
        st.caption("最大跌幅為模擬淨值從歷史高點到後續低點的最大跌幅，並非未來損失上限。")
        if source == SYNTHETIC_SOURCE:
            st.warning("此回測採用合成行情，結果僅供操作示範，並非真實市場績效。")
        with st.expander("進階資料：回測淨值走勢", expanded=False):
            values = pd.concat([
                pd.Series([DEFAULT_INITIAL_CASH], index=[tested.initial_date]), tested.nav["KYC ML-BL"],
            ]) / DEFAULT_INITIAL_CASH
            chart = go.Figure(go.Scatter(x=values.index, y=values, mode="lines", line={"color": "#1B5E4A", "width": 3}))
            chart.update_layout(template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                                font={"color": "#0F172A"}, height=300, margin={"l": 10, "r": 10, "t": 15, "b": 10},
                                yaxis_title="模擬淨值（起始為 1）")
            st.plotly_chart(chart, width="stretch", key="client_research_chart", config={"displayModeBar": False})

    stress_entry = st.session_state.get("client_research_stress")
    if stress_entry is not None and stress_entry[0] == key:
        _, stress, source, updated, last_day = stress_entry
        st.markdown("##### 危機情境模擬")
        a, b, c = st.columns(3)
        a.metric("壓力下年化波動", f"{stress.stressed_volatility:.1%}")
        b.metric("最差 5% 情境平均期末損失", f"{stress.cvar_95:.1%}")
        c.metric("模擬路徑最大跌幅第 95 百分位", f"{stress.drawdown_p95:.1%}")
        updated_at = pd.Timestamp(updated).tz_convert("Asia/Taipei")
        st.caption(f"{source}｜最後行情日 {last_day.date()}｜讀取於 {updated_at:%Y-%m-%d %H:%M}（台北）｜"
                   f"{stress.horizon_days} 個交易日、{stress.simulations:,} 條模擬路徑。")
        st.caption("以目前建議權重模擬，假設風險資產波動升至 1.8 倍、彼此相關提高，並假設下跌；"
                   "每日維持固定權重，未扣交易費用。這些是情境估計，並非最大可能損失。")
        if source == SYNTHETIC_SOURCE:
            st.warning("此情境模擬採用合成行情，僅供操作示範。")

    st.caption("研究與模擬用途；歷史回測不代表未來績效，情境模擬不構成投資建議。")


def show_recommendation(result: Recommendation, profile: InvestorProfile) -> None:
    """Present the current market context and a plain-language portfolio comparison."""
    if result["market_source"] == SYNTHETIC_SOURCE:
        st.warning("此配置使用固定種子合成行情，僅供離線模擬展示，不可用於委託。")
    if result["ai_enabled"]:
        if result["regime"] == "High Vol":
            title = "市場起伏較大"
            explanation = "近期價格波動較明顯。AI 在分析時更重視基本面與市場環境，並依您的風險限制安排配置。"
        else:
            title = "市場相對平穩"
            explanation = "近期價格起伏較緩和。AI 在分析時更重視近期價格走勢，並依您的風險限制安排配置。"
    else:
        title = "依照您的風險畫像配置"
        explanation = "目前已關閉 AI 市場觀點，建議依市場參考資料和您的財務狀況計算。"
    st.markdown(f'<div class="market-card"><h4>{title}</h4><p>{explanation}</p></div>', unsafe_allow_html=True)
    st.caption(f"配置資料截至 {pd.Timestamp(result['as_of']).date()}。預期報酬與波動是估計值。")
    st.caption("一般參考配置按資產類別分配，未套用個人風險限制。")
    risky_weight = sum(weight for ticker, weight in result["weights"].items()
                       if asset_class(ticker) in RISKY_ASSET_CLASSES)
    defensive_weight = sum(weight for ticker, weight in result["weights"].items()
                           if asset_class(ticker) in DEFENSIVE_ASSET_CLASSES)
    estimated_return = result["metrics"]["您的投資組合"]["預期年化報酬"]
    estimated_volatility = result["metrics"]["您的投資組合"]["預估年化波動"]
    st.markdown("##### 為什麼是這樣配置？")
    st.write(f"系統依財務能力和問卷結果設定高風險上限 {profile.constraints.max_risky_weight:.0%}，"
             f"防禦資產下限 {profile.constraints.min_defensive_weight:.0%}。本次建議分別為 "
             f"{risky_weight:.1%} 和 {defensive_weight:.1%}。")
    st.write(f"預估年化波動為 {estimated_volatility:.1%}：這是根據歷史資料估算的年度波動程度，"
             "不代表一年最多只會虧損這個比例。")
    required = profile.risk_need.required_ror
    if required is not None:
        st.write(f"目前目標約需年化 {required:.1%}，模型估計報酬約 {estimated_return:.1%}。"
                 + ("估計報酬較低，可考慮增加投入、延長期限或調整目標。" if estimated_return < required
                    else "估計報酬不低於需求，但實際結果仍可能不同，請定期檢視。"))
    else:
        st.write("目前無法以單一報酬率比較目標；請查看財務健檢的進階資料，確認投入與期限。")
    st.caption("以上比較未完整涵蓋稅費、換匯、通膨或報酬路徑，不能保證達標。")
    if result["fallback"]:
        st.warning(str(result["fallback"]))
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("您的目標配置")
        weights = pd.Series(result["weights"])
        chart = go.Figure(go.Pie(
            labels=weights.index, values=weights.values, hole=.64, marker={"colors": COLORS},
            textinfo="label+percent", sort=False, hovertemplate="%{label} %{percent}<extra></extra>",
        ))
        chart.update_layout(height=350, margin={"l": 10, "r": 10, "t": 15, "b": 10}, showlegend=False)
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False}, key="client_donut")
    with right:
        st.subheader("與一般參考配置比較")
        metrics = pd.DataFrame(result["metrics"]).T
        chart = go.Figure()
        for metric, color in (("預期年化報酬", "#218679"), ("預估年化波動", "#d6a464")):
            chart.add_bar(x=metrics.index, y=metrics[metric], name=metric, marker_color=color,
                          hovertemplate="%{y:.2%}<extra></extra>")
        chart.update_layout(barmode="group", template="plotly_white", height=350,
                            margin={"l": 10, "r": 10, "t": 20, "b": 10},
                            legend={"orientation": "h", "y": 1.15})
        chart.update_yaxes(tickformat=".0%")
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False}, key="client_comparison")
    st.markdown(f'<div class="risk-disclosure">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.markdown("##### 智慧顧問：配置與再平衡")
    for item in rule_advice(profile, result["weights"]):
        st.write(f"• {item}")
    with st.expander("進階資料：配置模型", expanded=False):
        updated = pd.Timestamp(result["market_updated_at"]).tz_convert("Asia/Taipei")
        st.caption(f"行情來源 {result['market_source']}｜更新 {updated:%Y-%m-%d %H:%M}（台北）｜"
                   f"最後行情日期 {pd.Timestamp(result['market_last_observation']).date()}")
        if "saved_at" in result:
            saved = pd.Timestamp(result["saved_at"]).tz_convert("Asia/Taipei")
            st.caption(f"配置快照儲存於 {saved:%Y-%m-%d %H:%M}（台北）。")
        if not result["ai_enabled"]:
            st.caption("本次未啟用 AI 市場觀點。")
        else:
            st.write("實際執行的市場模型")
            st.write(" ＋ ".join(result["model_names"]))
            st.caption(f"每次訓練使用最近 {result.get('training_periods', DEFAULT_MONTHLY_TRAINING_PERIODS)} 個月的樣本；"
                       "行情還需額外期間計算指標與校準。")
        if result["ai_enabled"] and result.get("signal_percentiles"):
            scores = result["signal_percentiles"]
            st.write("各標的模型相對排名與建議配置")
            st.dataframe(pd.DataFrame([
                {"標的": ticker, "模型相對百分位": f"{scores[ticker]:.0%}", "建議權重": f"{weight:.1%}"}
                for ticker, weight in result["weights"].items() if ticker in scores
            ]), hide_index=True, width="stretch")
            st.caption("百分位僅表示本次資產池內的模型相對排名，不是上漲機率或預期報酬；"
                       "最終權重另受市場基準、個人觀點及風險限制影響。")
        st.write("稅務與匯率提醒：美股 ETF 現金配息對非美籍投資人通常有 30% 預扣稅；實際稅率依投資人身分與適用稅約而異。系統以美元計價，未含新臺幣換匯匯差。")


def show_account(
    agent: RoboExecutionAgent, state: AccountState, result: Recommendation, profile: InvestorProfile,
    *, cutoff: pd.Timestamp,
) -> None:
    """Display current account and an approved, time-limited order preview."""
    st.subheader("我的投資帳戶")
    st.caption("帳戶資料為上次載入時的快照；請按「載入／更新帳戶資料」取得最新狀態。")
    targets = tuple(result["weights"])
    symbols = tuple(sorted(set(state.positions) | set(targets)))
    quote_scope = (state.account_id, targets, symbols)
    quote_key = (*quote_scope, cutoff)
    if st.button("更新帳戶報價", disabled=not symbols or result["market_source"] != YAHOO_SOURCE):
        st.session_state.pop("client_basket", None)
        st.session_state.pop("client_last_quotes", None)
        try:
            with st.spinner("正在取得最新可用報價…"):
                history = download_history(symbols, cutoff)
                if history.close.index[-1] < pd.Timestamp(result["market_last_observation"]):
                    raise MarketDataError(f"{history.source} 回傳的歷史行情早於配置快照，請稍後更新報價。")
                live_quotes = download_live_quotes(symbols)
                if agent.mode == "alpaca" and any(currency != "USD" for currency in (live_quotes.currencies or {}).values()):
                    raise MarketDataError("Alpaca Paper 美股帳戶僅支援美元標的，請改用本機模擬帳戶查看外幣標的。")
                st.session_state["client_last_quotes"] = (quote_key, live_quotes, history.close)
            st.session_state.pop("client_quote_error", None)
        except (ValueError, RuntimeError, OSError) as error:
            st.session_state["client_quote_error"] = (quote_scope, str(error))
    stored_quotes = st.session_state.get("client_last_quotes")
    quote: LiveQuotes | None = None
    risk_history: pd.DataFrame | None = None
    if isinstance(stored_quotes, tuple) and len(stored_quotes) == 3 and stored_quotes[0] == quote_key:
        quote = stored_quotes[1]
        risk_history = stored_quotes[2]
    failure = st.session_state.get("client_quote_error")
    block_reason = failure[1] if failure is not None and failure[0] == quote_scope else None
    if quote is not None:
        try:
            quote.check_freshness()
        except MarketDataError as error:
            block_reason = str(error)
    prices = quote.prices if quote is not None else {}
    cash = float(state.cash)
    rows = []
    value = 0.0
    profit = 0.0
    if quote is not None:
        for symbol, holding in state.positions.items():
            qty, cost, price = float(holding.qty), float(holding.average_cost), prices[symbol]
            value += qty * price
            profit += qty * (price - cost)
            rows.append({
                "標的": symbol, "股數": qty, "平均成本": cost, "參考價格": price,
                "持倉市值": qty * price, "未實現損益": qty * (price - cost), "報價時間": quote.times[symbol],
            })
    nav = cash + value if quote is not None or not state.positions else None
    one, two, three = st.columns(3)
    one.metric("總資產", f"USD {nav:,.2f}" if nav is not None else "—")
    two.metric("可用現金", f"USD {cash:,.2f}")
    three.metric("未實現損益", f"USD {profit:,.2f}" if nav is not None else "—")
    st.caption("資產及帳戶金額以美元顯示，問卷目標以新臺幣填寫。")
    if quote is not None:
        updated = pd.Timestamp(quote.updated_at).tz_convert("Asia/Taipei")
        st.caption(f"報價來源 {quote.source}｜更新 {updated:%Y-%m-%d %H:%M:%S}（台北）。"
                   "採最新可取得的 1 分鐘價格，可能延遲。")
        if quote.currencies and any(currency != "USD" for currency in quote.currencies.values()):
            st.caption("外幣報價已依即時匯率換算為美元；本機模擬使用換算後價格。")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    elif not state.positions:
        st.caption("目前尚無持倉。")
    else:
        st.info("請更新帳戶報價，以計算持倉價值與損益。")
        st.dataframe(pd.DataFrame([
            {"標的": ticker, "股數": float(pos.qty), "平均成本": float(pos.average_cost)}
            for ticker, pos in state.positions.items()
        ]), hide_index=True, width="stretch")

    st.subheader("AI 代理的調整建議")
    st.info("目前使用本機模擬帳戶。" if agent.mode == "local" else
            "目前使用 Alpaca Paper 模擬帳戶；委託會傳送到 Alpaca Paper。")
    if result["market_source"] != YAHOO_SOURCE:
        block_reason = "此配置使用合成行情，僅供離線演示，不能用於委託。請改用 Yahoo Finance 重新產生配置。"
    if not result["volatility_met"]:
        volatility_reason = "目前建議的預估波動高於您的設定上限，請重新產生符合限制的配置。"
        block_reason = f"{block_reason} {volatility_reason}" if block_reason else volatility_reason
    if block_reason is not None:
        st.warning(f"安全檢查未通過，已暫停再平衡委託。{block_reason}")
        st.session_state.pop("client_basket", None)
    elif quote is None:
        st.info("更新帳戶報價後，可檢查建議委託。")
    if quote is not None and block_reason is None:
        if st.button("檢查是否需要調整"):
            st.session_state.pop("client_basket", None)
            try:
                with st.spinner("正在檢查帳戶與調整建議…"):
                    quote.check_freshness()
                    basket = agent.generate_rebalance_orders(
                        result["weights"], prices, rebalance_band=profile.constraints.rebalance_band,
                    )
                st.session_state["client_basket"] = {"basket": basket, "quote": quote, "recommendation": result}
            except MarketDataError as error:
                st.session_state["client_quote_error"] = (quote_scope, str(error))
                st.rerun()
            except (ExecutionError, ValueError, OSError) as error:
                st.error(str(error))

    basket: OrderBasket | None = None
    saved = st.session_state.get("client_basket")
    if quote is not None and saved is not None and saved["recommendation"] is result and saved["quote"] is quote:
        candidate: OrderBasket = saved["basket"]
        if state.account_id != candidate.account_id or state.revision != candidate.account_revision:
            st.warning("帳戶已變動，請重新檢查委託。")
            st.session_state.pop("client_basket", None)
        else:
            st.info(candidate.reason)
            review = candidate.review_df
            for column in ("weight_before", "target_weight", "weight_after"):
                review[column] = (review[column] * 100).round(2)
            st.dataframe(review.rename(columns={
                "ticker": "標的", "weight_before": "目前權重 (%)", "target_weight": "目標權重 (%)",
                "weight_after": "預估調整後權重 (%)", "reason": "處理原因",
            }), hide_index=True, width="stretch")
            st.caption(f"個別標的偏離未超過 {profile.constraints.rebalance_band:.1%} 不調整；"
                       f"低於 USD {DEFAULT_MIN_ORDER_VALUE_USD} 的委託不送出。"
                       "現金優先補齊可能使部分持倉仍偏離目標，請檢視預估權重。")
            if candidate.needs_rebalance:
                st.write("以下委託依序先賣出、再買入。")
                st.dataframe(candidate.orders_df.rename(columns={
                    "ticker": "標的", "action": "方向", "qty": "股數", "reference_price": "參考價格",
                    "estimated_trade_value": "預估金額", "estimated_commission": "預估手續費",
                }), hide_index=True, width="stretch")
                st.dataframe(pd.DataFrame([
                    {"標的": ticker, "報價時間": quote.times[ticker]} for ticker in candidate.orders_df["ticker"]
                ]), hide_index=True, width="stretch")
                st.caption(f"預估總手續費 USD {candidate.estimated_commission:,.2f}。"
                           "本機以參考價格成交，Alpaca 使用當日限價單。")
                if agent.mode == "alpaca":
                    st.caption("券商可能部分成交或價格變動；預估權重不保證是實際結果，"
                               "提交後請確認成交狀態並重新檢視帳戶風險。")
                try:
                    if risk_history is None:
                        raise ValueError("缺少歷史行情，請重新更新帳戶報價。")
                    risk = assess_projected_risk(candidate, profile.constraints, risk_history)
                    st.caption(f"預估調整後：高風險 {risk.risky_weight:.2%}｜防禦資產與現金 {risk.defensive_weight:.2%}｜"
                               f"年化波動 {risk.annual_volatility:.2%}。波動依近期共同歷史資料估算。")
                    if risk.violations:
                        block_reason = " ".join(risk.violations)
                        st.error(f"預估調整後不符合風險限制，已停用委託。{block_reason}")
                    else:
                        st.success("預估調整後符合目前風險限制；實際成交與市場變動仍可能改變結果。")
                        basket = candidate
                except (ValueError, KeyError, ArithmeticError) as error:
                    block_reason = str(error)
                    st.error(f"無法確認調整後風險，已停用委託。{block_reason}")
    st.markdown(f'<div class="risk-disclosure">{DISCLAIMER} 請確認委託內容及預估成本後再執行模擬下單。</div>',
                unsafe_allow_html=True)
    submit = st.button("🚀 確認授權 AI 代理執行下單", type="primary", key="client_submit_rebalance",
                       disabled=basket is None or quote is None or block_reason is not None)
    if submit and basket is not None and quote is not None and block_reason is None:
        try:
            with st.spinner("正在處理委託…"):
                quote.check_freshness()
                if risk_history is None:
                    raise ValueError("缺少歷史行情，請重新更新帳戶報價。")
                risk = assess_projected_risk(basket, profile.constraints, risk_history)
                if risk.violations:
                    raise ValueError("預估調整後不符合風險限制：" + " ".join(risk.violations))
                fills = agent.execute_orders(basket)
            st.session_state["client_receipts"] = fills
            st.session_state.pop("client_basket", None)
            st.session_state.pop("client_account_state", None)
            st.rerun()
        except MarketDataError as error:
            st.session_state["client_quote_error"] = (quote_scope, str(error))
            st.rerun()
        except (ExecutionError, ValueError, OSError) as error:
            st.error(str(error))

    receipts = st.session_state.get("client_receipts")
    if receipts is not None:
        st.subheader("最近一次委託回報")
        st.dataframe(receipts, hide_index=True, width="stretch")
        if agent.mode == "alpaca" and not receipts.empty and not receipts["status"].eq("FILLED").all():
            st.warning("部分委託尚未完全成交，請到券商確認狀態。")

    st.subheader("交易紀錄")
    if agent.mode == "local" and st.session_state.get("client_account_history") is not None:
        history = st.session_state["client_account_history"]
        st.caption("此紀錄包含本機帳戶重置前的成交。")
        st.dataframe(history, hide_index=True, width="stretch")
        st.download_button("下載交易紀錄 CSV", history.to_csv(index=False).encode("utf-8-sig"),
                           "trade_history.csv", "text/csv", on_click="ignore")
    elif agent.mode == "alpaca":
        try:
            history_error = st.session_state.get("client_account_history_error")
            if history_error:
                raise ExecutionError(history_error)
            history_data = st.session_state.get("client_account_history")
            if not isinstance(history_data, list):
                raise ExecutionError("無法讀取券商交易紀錄。")
            history = pd.DataFrame(history_data)
            if not history.empty:
                cols = [column for column in ("id", "symbol", "side", "qty", "filled_qty", "filled_avg_price",
                                               "status", "filled_at", "submitted_at") if column in history]
                st.dataframe(history[cols], hide_index=True, width="stretch")
                st.download_button("下載交易紀錄 CSV", history[cols].to_csv(index=False).encode("utf-8-sig"),
                                   "alpaca_orders.csv", "text/csv", on_click="ignore")
            else:
                st.caption("目前沒有交易紀錄。")
        except (ExecutionError, OSError, ValueError) as error:
            st.warning(str(error))
    else:
        st.caption("目前沒有交易紀錄。")


def render_client_app() -> None:
    st.markdown(
        '<div class="hero"><div class="eyebrow">YOUR FINANCIAL JOURNEY</div>'
        '<h1>讓投資，回到生活的節奏。</h1>'
        '<p>從了解自己開始，建立適合您的投資計畫。</p></div>', unsafe_allow_html=True,
    )
    reset_scope = st.session_state.pop("privacy_reset_confirmation", None)
    if reset_scope:
        st.session_state[f"privacy_delete_confirm_{reset_scope}"] = False
    if st.session_state.pop("privacy_deleted", False):
        st.success("已刪除所選本機資料，並清除相關畫面快取。")
    with st.sidebar:
        privacy_controls()
        if RECORD_PATH.is_file():
            st.button("載入上次健檢與建議紀錄", key="client_restore_records", on_click=restore_client_records,
                      help="包含本機 JSON 內的問卷回答、風險畫像與配置快照。", width="stretch")
    restore_error = st.session_state.pop("client_restore_error", None)
    if restore_error:
        st.warning(f"無法載入本機紀錄。{restore_error}")
    elif st.session_state.pop("client_restore_success", False):
        st.success("已載入本機健檢與可用的配置紀錄。")
    ai_enabled, cgu_url, cgu_model, cgu_key, ollama_url, ollama_model, allow_ollama = sidebar()
    tabs = st.tabs(("① 財務健檢", ADVICE_TAB, "③ 我的投資帳戶"),
                   key="client_steps", on_change="rerun")
    with tabs[0]:
        st.caption("先了解您的目標與財務狀況，再依風險承受度建立投資計畫。")
        profile = render_kyc(cgu_url, cgu_model, cgu_key, ollama_url, ollama_model, allow_ollama)

    with tabs[1]:
        st.header("為您準備的投資計畫")
        st.caption("依照健檢結果與市場資料產生配置；一般使用者可直接使用預設設定。")
        st.session_state.setdefault("client_assets", DEFAULT_ASSETS)
        st.session_state["client_assets_widget"] = ", ".join(st.session_state["client_assets"])

        def save_assets() -> None:
            value = st.session_state["client_assets_widget"]
            st.session_state["client_assets"] = parse_symbols(value)

        with st.popover("進階設定｜標的、行情與模型", width="stretch"):
            st.markdown("**投資標的池**")
            st.text_input("投資標的", key="client_assets_widget", on_change=save_assets,
                          help="輸入 Yahoo Finance 代號，以逗號分隔。")
            st.caption("未辨識的代號會以股票類資產處理。")
            st.caption("配置與本機模擬帳戶以美元計價；外幣標的以 Yahoo 匯率換算。")
            st.markdown("**行情資料**")
            def change_market_source() -> None:
                st.session_state.pop("client_market_error", None)
                st.session_state.pop("client_basket", None)

            market_source = st.selectbox("行情來源", (YAHOO_SOURCE, SYNTHETIC_SOURCE), key="client_market_source",
                                         on_change=change_market_source)
            st.caption("離線模式使用固定種子合成行情，僅供模擬展示，不可下單。")
            st.markdown("**模型訓練期間**")
            training_periods = int(st.number_input(
                "每次訓練使用的月數", min_value=MIN_MONTHLY_TRAINING_PERIODS,
                max_value=MAX_MONTHLY_TRAINING_PERIODS, value=DEFAULT_MONTHLY_TRAINING_PERIODS,
                step=1, key="client_training_months",
                help="預設 20 個月；增加月數需要更長的共同歷史行情，也可能延長運算時間。",
            ))
            st.caption("這是模型訓練期間，不是投資年限或回測年數。資料不足時請縮短期間或更換歷史較長的標的。")
            symbols = st.session_state["client_assets"]
            symbols_valid = valid_symbols(symbols)
            st.markdown("**個人市場看法（選填）**")
            st.caption("可對多個標的設定看法。新增的代碼也會加入投資標的池，並參與配置計算。")

            def add_view_symbol() -> None:
                entered = parse_symbols(st.session_state.get("client_new_view_symbol", ""))
                if len(entered) != 1 or not valid_symbols((entered[0], "SPY")):
                    st.session_state["client_view_symbol_error"] = "請輸入一個有效的 Yahoo Finance 股票或 ETF 代碼，例如 AAPL 或 0050.TW。"
                    return
                ticker = entered[0]
                st.session_state["client_assets"] = tuple(dict.fromkeys((*st.session_state["client_assets"], ticker)))
                st.session_state["client_assets_widget"] = ", ".join(st.session_state["client_assets"])
                selected = st.session_state.get("client_view_symbols", [])
                st.session_state["client_view_symbols"] = list(dict.fromkeys((*selected, ticker)))
                st.session_state["client_new_view_symbol"] = ""
                st.session_state.pop("client_view_symbol_error", None)

            new_symbol, add_symbol = st.columns([3, 1], vertical_alignment="bottom")
            with new_symbol:
                st.text_input("新增標的代碼", key="client_new_view_symbol", placeholder="例如 AAPL、0050.TW")
            with add_symbol:
                st.button("加入標的", key="client_add_view_symbol", on_click=add_view_symbol, width="stretch")
            if st.session_state.get("client_view_symbol_error"):
                st.warning(st.session_state["client_view_symbol_error"])
            st.session_state["client_view_symbols"] = [
                ticker for ticker in st.session_state.get("client_view_symbols", []) if ticker in symbols
            ]
            selected_views = st.multiselect("設定看法的標的", symbols, key="client_view_symbols")
            view_rows = []
            for ticker in selected_views:
                with st.container(border=True):
                    st.markdown(f"**{ticker}**")
                    return_col, confidence_col = st.columns(2)
                    with return_col:
                        annual = st.number_input("預期年化超額報酬（%）", min_value=-100.0, max_value=100.0,
                                                 value=5.0, step=1.0, key=f"client_view_return_{ticker}",
                                                 help="相對現金的年化報酬；負值表示看壞。") / 100
                    with confidence_col:
                        confidence = st.number_input("信心水準（%）", min_value=1.0, max_value=99.0,
                                                     value=50.0, step=1.0, key=f"client_view_confidence_{ticker}") / 100
                    view_rows.append((ticker, annual, confidence))
            view = tuple(view_rows) or None
        cutoff = latest_us_data_cutoff()
        last_completed_month = (cutoff + pd.Timedelta(days=1)).to_period("M")
        decision_cycle = str(last_completed_month)
        key = (symbols, ai_enabled, view, profile, decision_cycle, market_source, training_periods)
        if profile is None:
            st.info("先完成財務健檢，讓我們了解您的投資目標。")
        elif not symbols_valid:
            st.error("請在進階設定輸入至少兩個有效的投資標的。")
        elif st.button("產生我的投資建議", type="primary"):
            for state_key in ("client_recommendation", "client_basket", "client_last_quotes", "client_quote_error",
                              "client_market_error"):
                st.session_state.pop(state_key, None)
            try:
                with st.spinner("正在分析市場並安排您的投資計畫…"):
                    result = calculate_recommendation(symbols, profile, ai_enabled, view, cutoff=cutoff,
                                                      source=market_source, training_periods=training_periods)
                kyc: KYCRecord | None = st.session_state.get("client_kyc_record")
                if kyc is not None:
                    try:
                        result = save_advice(RECORD_PATH, kyc, symbols, view, decision_cycle, result).recommendation
                    except (OSError, ValueError) as error:
                        st.warning(f"建議已產生，但無法儲存到本機。{error}")
                else:
                    st.warning("建議已產生。請重新提交健檢，才能一起儲存健檢與建議紀錄。")
                if "saved_at" in result:
                    st.session_state.pop("client_archived_recommendation", None)
                st.session_state["client_recommendation"] = (key, result)
            except MarketDataError as error:
                st.session_state["client_market_error"] = str(error)
            except (ValueError, RuntimeError, OSError) as error:
                st.error(str(error))

        def switch_to_synthetic() -> None:
            st.session_state["client_market_source"] = SYNTHETIC_SOURCE
            st.session_state.pop("client_market_error", None)
            st.session_state.pop("client_basket", None)

        if market_source == YAHOO_SOURCE and st.session_state.get("client_market_error"):
            st.button("切換至離線合成行情", key="client_use_synthetic", on_click=switch_to_synthetic)

        saved = st.session_state.get("client_recommendation")
        archived: AdviceRecord | None = st.session_state.get("client_archived_recommendation")
        market_error = st.session_state.get("client_market_error")
        current = None
        if market_error:
            st.warning(f"行情熔斷，已暫停再平衡委託。{market_error} 可切換至離線合成行情進行模擬。")
        elif profile is not None and symbols_valid and saved is not None and saved[0] == key and "market_source" in saved[1]:
            current = saved[1]
        elif archived is not None and profile is not None and (
            archived.symbols, archived.recommendation["ai_enabled"], archived.personal_view, archived.decision_cycle,
            archived.recommendation["market_source"],
            archived.recommendation.get("training_periods", DEFAULT_MONTHLY_TRAINING_PERIODS),
        ) == (symbols, ai_enabled, view, decision_cycle, market_source, training_periods):
            current = archived.recommendation
        if current is not None:
            if archived is not None and current is archived.recommendation:
                st.caption("已載入本機配置快照。執行前需重新檢核歷史行情與帳戶報價。")
            show_recommendation(current, profile)
            st.subheader("了解歷史表現與投資風險")
            st.caption("可選擇查看模擬結果；分析不會影響目前配置或執行帳戶。")
            show_research_summary(current, profile, view)
        elif archived is not None:
            with st.expander("上次儲存的配置建議", expanded=False):
                st.info("此快照供查閱。請依目前設定重新產生建議，才能設定委託。")
                if profile is not None:
                    show_recommendation(archived.recommendation, profile)
        elif saved is not None:
            st.info("您的設定已變更，請重新產生投資建議。")

    with tabs[2]:
        active_recommendation = key if current is not None else None
        if st.session_state.get("client_account_recommendation_key") != active_recommendation:
            st.session_state.pop("client_basket", None)
            st.session_state["client_account_recommendation_key"] = active_recommendation
        if profile is None or current is None:
            if market_error:
                st.warning(f"行情熔斷，請重新產生配置建議。{market_error}")
                st.button("🚀 確認授權 AI 代理執行下單", type="primary", key="client_submit_rebalance", disabled=True)
            else:
                st.info("請先完成 ① 財務健檢問卷，並在 ② 產生配置建議後，再設定執行帳戶。")
            target = "① 財務健檢" if profile is None else ADVICE_TAB

            def go_to_required_step() -> None:
                st.session_state["client_steps"] = target

            st.button("前往財務健檢" if profile is None else "前往投資建議", key="client_required_step",
                      on_click=go_to_required_step)
            return
        agent = account_settings()
        if st.button("載入／更新帳戶資料", key="client_load_account"):
            st.session_state.pop("client_account_state", None)
            st.session_state.pop("client_account_history", None)
            st.session_state.pop("client_account_history_error", None)
            try:
                with st.spinner("正在載入帳戶資料…"):
                    state = agent.get_account_state()
                    if agent.mode == "local" and agent.history_path.exists():
                        st.session_state["client_account_history"] = pd.read_csv(agent.history_path)
                    elif agent.mode == "alpaca":
                        try:
                            history = agent._request("GET", "/orders", params={"status": "all", "limit": "500", "direction": "desc"})
                            st.session_state["client_account_history"] = history
                        except (ExecutionError, OSError, ValueError) as error:
                            st.session_state["client_account_history_error"] = str(error)
                st.session_state["client_account_state"] = state
            except (ExecutionError, OSError, ValueError) as error:
                st.error(str(error))
        state = st.session_state.get("client_account_state")
        if state is not None:
            show_account(agent, state, current, profile, cutoff=cutoff)
        else:
            st.info("按下按鈕以載入帳戶資料。")
