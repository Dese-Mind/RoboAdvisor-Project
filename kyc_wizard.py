"""Three-step questionnaire; the durable draft survives hidden Streamlit widgets."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from client_records import KYCRecord

from kyc_engine import (
    ContributionMethod, DebtType, Dependents, FinancialInputs, GoalInputs, GoalType,
    IncomeStability, InvestmentExperience, MAX_ANSWER_CHARS, OPEN_QUESTIONS, QUESTIONS,
    PersonalBackground, assess_risk_ability, assess_risk_need,
)

_DRAFT = "client_kyc_wizard_draft"
_WIDGET_PREFIX = "_client_wizard_"


def _remember(name: str) -> None:
    st.session_state[_DRAFT][name] = st.session_state[_WIDGET_PREFIX + name]


def _widget(kind: str, name: str, label: str, *, default: object, **kwargs: object) -> object:
    """Use a disposable widget key plus a persistent, separate draft value."""
    draft = st.session_state.setdefault(_DRAFT, {})
    draft.setdefault(name, default)
    key = _WIDGET_PREFIX + name
    if key not in st.session_state:
        st.session_state[key] = draft[name]
    return getattr(st, kind)(label, key=key, on_change=_remember, args=(name,), **kwargs)


def _money(name: str, label: str, default: float = 0.0) -> None:
    _widget("number_input", name, f"{label}（萬元，新臺幣）", default=default,
            min_value=0.0, step=0.1, format="%.4f")


def _amount(draft: Mapping[str, object], name: str) -> int:
    value = float(draft[name])
    if not math.isfinite(value) or value < 0:
        raise ValueError("金額須為有限的非負數。")
    return round(value * 10_000)


def _goal(draft: Mapping[str, object], goal_options: Mapping[str, GoalType]) -> GoalInputs:
    label = str(draft["goal"])
    months = int((Decimal(str(draft["horizon"])) * 12).to_integral_value(rounding=ROUND_HALF_UP))
    return GoalInputs.from_months(
        goal_options[label], _amount(draft, "target"), _amount(draft, "principal"),
        _amount(draft, "contribution"), months,
        goal_description=str(draft.get("goal_text", "")).strip() if goal_options[label] is GoalType.OTHER else "",
    )


def _background(draft: Mapping[str, object]) -> PersonalBackground:
    return PersonalBackground(int(draft["age"]), IncomeStability(draft["income_stability"]),
                              Dependents(draft["dependents"]), InvestmentExperience(draft["experience"]),
                              ContributionMethod(draft["contribution_method"]))


def _finances(draft: Mapping[str, object]) -> FinancialInputs:
    labels = tuple(draft["debt_labels"])
    debt = _amount(draft, "debt")
    if "無負債" in labels and (len(labels) > 1 or debt > 0):
        raise ValueError("「無負債」不可與其他負債類型或負債餘額同時填寫。")
    mapping = {"房屋貸款": DebtType.LONG_MORTGAGE, "汽車貸款": DebtType.OTHER,
               "就學貸款": DebtType.OTHER, "信用貸款": DebtType.OTHER, "信用卡循環": DebtType.HIGH_INTEREST}
    types = tuple(dict.fromkeys(mapping[label] for label in labels if label in mapping))
    return FinancialInputs(_amount(draft, "income"), _amount(draft, "expenses"), _amount(draft, "liquid"),
                           _amount(draft, "property"), debt, types, _amount(draft, "cash_needed"),
                           labels, str(draft.get("debt_notes", "")).strip())


def restore_draft(kyc: KYCRecord, goal_options: Mapping[str, GoalType]) -> None:
    """Populate a draft from an existing saved questionnaire without scoring it again."""
    goal, background, finances = kyc.profile.goal_inputs, kyc.profile.personal_background, kyc.finances
    draft: dict[str, object] = {}
    if goal is not None:
        draft.update(goal=next(label for label, kind in goal_options.items() if kind == goal.goal),
                     goal_text=goal.goal_description, horizon=goal.horizon_years,
                     target=goal.target_amount / 10_000, principal=goal.investable_principal / 10_000,
                     contribution=goal.monthly_contribution / 10_000)
    if background is not None:
        draft.update(age=background.age, income_stability=background.income_stability.value,
                     dependents=background.dependents.value, experience=background.investment_experience.value,
                     contribution_method=background.contribution_method.value)
    for name, value in {"income": finances.annual_income, "expenses": finances.monthly_expenses,
                        "liquid": finances.liquid_assets, "property": finances.real_estate,
                        "debt": finances.total_debt, "cash_needed": finances.cash_needed_12m}.items():
        draft[name] = value / 10_000
    draft.update(debt_labels=list(finances.debt_labels), debt_notes=finances.debt_notes,
                 use_cgu=kyc.use_cgu, **kyc.choices, **kyc.open_answers)
    st.session_state[_DRAFT] = draft
    for key in list(st.session_state):
        if key.startswith(_WIDGET_PREFIX):
            del st.session_state[key]


def render(goal_options: Mapping[str, GoalType]) -> tuple[GoalInputs, FinancialInputs, PersonalBackground,
                                                            dict[str, int], dict[str, str], bool] | None:
    draft = st.session_state.setdefault(_DRAFT, {})
    step = st.session_state.setdefault("kyc_wizard_step", 1)
    titles = ("基本背景與投資目標", "目前財務狀況", "面對波動的反應")
    st.caption(f"財務健檢　·　步驟 {step} / 3")
    st.subheader(titles[step - 1])
    st.progress(step / 3)
    if step == 1:
        one, two = st.columns(2)
        with one:
            _widget("number_input", "age", "年齡", default=30, min_value=18, max_value=100, step=1)
            _widget("selectbox", "income_stability", "職業與收入穩定度", default=IncomeStability.EMPLOYED.value,
                    options=[item.value for item in IncomeStability])
            _widget("selectbox", "dependents", "家庭撫養人數", default=Dependents.NONE.value,
                    options=[item.value for item in Dependents])
        with two:
            _widget("selectbox", "experience", "投資經驗年數", default=InvestmentExperience.NONE.value,
                    options=[item.value for item in InvestmentExperience])
            _widget("selectbox", "contribution_method", "預計投入方式", default=ContributionMethod.COMBINED.value,
                    options=[item.value for item in ContributionMethod],
                    help="只單筆投入時請將每月投入填 0；只定期投入且沒有本金時，請將本金填 0。")
        label = _widget("selectbox", "goal", "投資目的", default=next(iter(goal_options)), options=list(goal_options))
        if goal_options[str(label)] is GoalType.OTHER:
            _widget("text_input", "goal_text", "其他投資目的", default="")
        left, right = st.columns(2)
        with left:
            _money("target", "目標金額", 800.0)
            _money("principal", "現有可投資本金", 100.0)
        with right:
            _money("contribution", "每月定期投入", 2.0)
            _widget("number_input", "horizon", "距離目標（年 / Years）", default=15.0,
                    min_value=0.1, step=0.5, format="%.2f", help="可填小數年，計算時四捨五入為整月。")
    elif step == 2:
        st.caption("月支出包含例行還款；流動資產填可供生活調度的金額。請先保留短期用款與緊急預備金。")
        one, two = st.columns(2)
        with one:
            _money("income", "年收入（稅後）", 120.0)
            _money("expenses", "每月支出", 4.5)
            _money("cash_needed", "一年內大額現金需求（例行支出以外）")
            _widget("multiselect", "debt_labels", "負債類型", default=["無負債"],
                    options=["無負債", "房屋貸款", "汽車貸款", "就學貸款", "信用貸款", "信用卡循環"])
            _widget("text_input", "debt_notes", "其他負債補充說明（選填）", default="")
        with two:
            _money("liquid", "流動資產", 80.0)
            _money("property", "不動產市值")
            _money("debt", "總負債餘額")
    else:
        st.caption("請依實際想法回答；點選整張選項卡即可選擇，每題單選。")
        with st.container(key="kyc_choice_cards"):
            for question in QUESTIONS:
                draft.setdefault(question.id, None)
                _widget("radio", question.id, f"{question.id}｜{question.prompt}", default=None,
                        options=list(range(len(question.choices))),
                        index=None if draft[question.id] is None else int(draft[question.id]),
                        format_func=lambda item, q=question: q.choices[item].text)
        with st.expander("情境補充問答（選填）", expanded=False):
            st.caption("若允許雲端補充診斷，已填寫的開放題與雷達分數會送至雲端；請勿輸入可識別個資。")
            for key, prompt in OPEN_QUESTIONS.items():
                _widget("text_area", key, f"{key}｜{prompt}", default="", max_chars=MAX_ANSWER_CHARS)
        _widget("checkbox", "use_cgu", "允許雲端補充診斷及顧問解說（需要 API 金鑰）", default=False,
                help="雲端診斷可能傳送開放題與雷達分數；顧問解說會傳送目標報酬、預備金月數、行為摘要及再平衡門檻。")

    left, right = st.columns(2)
    if step > 1 and left.button("← 上一步", key="client_wizard_previous"):
        st.session_state["kyc_wizard_step"] = step - 1
        st.rerun()
    submit = right.button("完成問卷並產生分析報告" if step == 3 else "下一步 →",
                          type="primary", key="client_wizard_next")
    if not submit:
        return None
    try:
        goal = _goal(draft, goal_options)
        background = _background(draft)
        assess_risk_need(goal)
        if step >= 2:
            finances = _finances(draft)
            assess_risk_ability(finances, goal.horizon_years, background=background)
        if step < 3:
            st.session_state["kyc_wizard_step"] = step + 1
            st.rerun()
        missing = [question.id for question in QUESTIONS if draft.get(question.id) is None]
        if missing:
            raise ValueError(f"請完成所有情境題，尚未回答：{'、'.join(missing)}。")
        choices = {question.id: int(draft[question.id]) for question in QUESTIONS}
        answers = {key: str(draft.get(key, "")) for key in OPEN_QUESTIONS}
        return goal, finances, background, choices, answers, bool(draft.get("use_cgu", False))
    except (ValueError, OverflowError) as error:
        st.warning(str(error))
        return None
