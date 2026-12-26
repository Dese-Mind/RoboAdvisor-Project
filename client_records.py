"""Versioned local JSON records for completed client questionnaires and recommendations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Iterator, TypedDict
from uuid import uuid4

from config import MAX_MONTHLY_TRAINING_PERIODS, MIN_MONTHLY_TRAINING_PERIODS, valid_symbols
from execution_agent import _atomic_write
from kyc_engine import (
    Constraints, ContributionMethod, DebtType, Dependents, FinancialInputs, GoalInputs,
    GoalType, IncomeStability, InvestmentExperience, InvestorProfile, MAX_ANSWER_CHARS, OPEN_QUESTIONS,
    PersonalBackground, RADAR_AXES, RiskAbility, RiskLevel, RiskNeed, TrafficLight, score_questionnaire,
)


RECORD_FILENAME = "client_advice.json"
SCHEMA_VERSION = 1
PersonalView = tuple[str, float, float]
PersonalViews = tuple[PersonalView, ...]


class RecommendationDetails(TypedDict):
    weights: dict[str, float]
    metrics: dict[str, dict[str, float]]
    regime: str
    as_of: str
    fallback: str
    volatility_met: bool
    ai_enabled: bool
    model_names: tuple[str, str]
    market_source: str
    market_updated_at: str
    market_last_observation: str


class Recommendation(RecommendationDetails, total=False):
    saved_at: str
    signal_percentiles: dict[str, float]
    training_periods: int


@dataclass(frozen=True)
class KYCRecord:
    id: str
    saved_at: str
    finances: FinancialInputs
    choices: dict[str, int]
    open_answers: dict[str, str]
    use_cgu: bool
    profile: InvestorProfile


@dataclass(frozen=True)
class AdviceRecord:
    kyc_id: str
    symbols: tuple[str, ...]
    personal_view: PersonalViews | None
    decision_cycle: str
    recommendation: Recommendation


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, kyc: KYCRecord, advice: AdviceRecord | None) -> None:
    record = {"version": SCHEMA_VERSION, "kyc": asdict(kyc), "advice": asdict(advice) if advice else None}
    content = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
    _atomic_write(path, content)


@contextmanager
def _write_lock(path: Path) -> Iterator[None]:
    """Serialize writers across browser sessions and desktop processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = None
    try:
        connection = sqlite3.connect(path.with_name(".client_advice_lock.sqlite3"), timeout=5)
        connection.execute("BEGIN EXCLUSIVE")
        yield
    except sqlite3.Error as error:
        raise OSError("無法鎖定本機健檢紀錄。") from error
    finally:
        if connection is not None:
            connection.close()


def save_kyc(
    path: Path, profile: InvestorProfile, finances: FinancialInputs,
    choices: dict[str, int], open_answers: dict[str, str], use_cgu: bool,
) -> KYCRecord:
    """Publish a completed questionnaire. A new questionnaire invalidates its old advice."""
    saved_profile = replace(profile, llm_raw_error=None)
    record = KYCRecord(uuid4().hex, _utc_now(), finances, choices.copy(), open_answers.copy(), use_cgu, saved_profile)
    with _write_lock(path):
        _write(path, record, None)
    return record


def delete_kyc_records(path: Path) -> bool:
    """Remove only the KYC/advice snapshot while holding the writers' lock."""
    with _write_lock(path):
        existed = path.is_file()
        path.unlink(missing_ok=True)
        return existed


def save_advice(
    path: Path, kyc: KYCRecord, symbols: tuple[str, ...], personal_view: PersonalViews | None,
    decision_cycle: str, recommendation: Recommendation,
) -> AdviceRecord:
    """Write advice and its exact parent questionnaire together in one atomic snapshot."""
    snapshot = recommendation.copy()
    snapshot["saved_at"] = _utc_now()
    advice = AdviceRecord(kyc.id, symbols, personal_view, decision_cycle, snapshot)
    with _write_lock(path):
        stored_kyc, _ = load_records(path)
        if stored_kyc.id != kyc.id:
            raise ValueError("本機已有另一份較新的健檢紀錄，請先載入後再儲存配置。")
        _write(path, kyc, advice)
    return advice


def _restore_kyc(data: dict) -> KYCRecord:
    finances = data["finances"]
    finances["debt_types"] = tuple(DebtType(value) for value in finances["debt_types"])
    finances["debt_labels"] = tuple(finances["debt_labels"])
    profile = data["profile"]
    need, ability = profile["risk_need"], profile["risk_ability"]
    need["level"] = RiskLevel(need["level"])
    ability["level"] = RiskLevel(ability["level"])
    ability["flags"] = tuple(ability["flags"])
    profile["risk_need"] = RiskNeed(**need)
    profile["risk_ability"] = RiskAbility(**ability)
    profile["behavioral_level"] = RiskLevel(profile["behavioral_level"])
    profile["traffic_light"] = TrafficLight(profile["traffic_light"])
    profile["constraints"] = Constraints(**profile["constraints"])
    profile["reasons"] = tuple(profile["reasons"])
    profile["debt_labels"] = tuple(profile["debt_labels"])
    goal = profile["goal_inputs"]
    if goal is not None:
        goal["goal"] = GoalType(goal["goal"])
        profile["goal_inputs"] = GoalInputs(**goal)
    background = profile["personal_background"]
    if background is not None:
        background["income_stability"] = IncomeStability(background["income_stability"])
        background["dependents"] = Dependents(background["dependents"])
        background["investment_experience"] = InvestmentExperience(background["investment_experience"])
        background["contribution_method"] = ContributionMethod(background["contribution_method"])
        profile["personal_background"] = PersonalBackground(**background)
    record = KYCRecord(**{**data, "finances": FinancialInputs(**finances), "profile": InvestorProfile(**profile)})
    _validate_kyc(record)
    return record


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_kyc(record: KYCRecord) -> None:
    profile, finances = record.profile, record.finances
    if datetime.fromisoformat(record.saved_at).tzinfo is None or type(record.use_cgu) is not bool:
        raise ValueError("健檢紀錄時間或診斷設定無效。")
    if not isinstance(record.id, str) or not re.fullmatch(r"[0-9a-f]{32}", record.id):
        raise ValueError("健檢紀錄識別碼無效。")
    if score_questionnaire(record.choices) != profile.radar_scores:
        raise ValueError("問卷選項與風險畫像不相符。")
    if (set(record.open_answers) != set(OPEN_QUESTIONS)
            or any(not isinstance(text, str) or len(text) > MAX_ANSWER_CHARS for text in record.open_answers.values())):
        raise ValueError("健檢紀錄的開放題無效。")
    supplemental = profile.open_response_radar_scores
    if supplemental is not None and (set(supplemental) != set(RADAR_AXES)
                                     or not all(_finite_number(value) for value in supplemental.values())):
        raise ValueError("補充診斷的雷達資料無效。")
    values = (finances.annual_income, finances.monthly_expenses, finances.liquid_assets,
              finances.real_estate, finances.total_debt, finances.cash_needed_12m)
    if not all(_finite_number(value) and value >= 0 for value in values):
        raise ValueError("健檢紀錄的財務資料無效。")
    goal = profile.goal_inputs
    if goal is None or not all(_finite_number(value) and value >= 0 for value in (
        goal.target_amount, goal.investable_principal, goal.monthly_contribution, goal.horizon_years,
    )) or goal.target_amount <= 0 or goal.horizon_years <= 0:
        raise ValueError("健檢紀錄的目標資料無效。")
    if not all(_finite_number(value) and 0 <= value <= 1 for value in asdict(profile.constraints).values()):
        raise ValueError("健檢紀錄的風控限制無效。")
    if not isinstance(profile.feedback, dict) or not all(isinstance(text, str) for text in profile.feedback.values()):
        raise ValueError("健檢紀錄的診斷建議無效。")
    for value in (profile.risk_score, profile.risk_aversion_A, profile.behavioral_score_raw,
                  profile.behavioral_score, profile.llm_score_adjustment):
        if not _finite_number(value):
            raise ValueError("健檢紀錄的風險分數無效。")
    for key, value in asdict(profile.risk_ability).items():
        if key not in ("level", "flags") and value is not None and not _finite_number(value):
            raise ValueError("健檢紀錄的財務指標無效。")
    if profile.risk_need.required_ror is None:
        if profile.risk_need.status not in ("cashflow_funded", "unfunded", "below_numeric_range", "above_numeric_range"):
            raise ValueError("健檢紀錄的目標報酬狀態無效。")
    elif not _finite_number(profile.risk_need.required_ror):
        raise ValueError("健檢紀錄的目標報酬無效。")


def _restore_advice(data: dict, kyc: KYCRecord) -> AdviceRecord:
    symbols = tuple(data["symbols"])
    recommendation = data["recommendation"]
    weights = recommendation["weights"]
    names = recommendation["model_names"]
    if (
        data["kyc_id"] != kyc.id or not valid_symbols(symbols) or len(set(symbols)) != len(symbols)
        or tuple(weights) != symbols or not all(_finite_number(value) and value >= 0 for value in weights.values())
        or not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-8)
        or type(recommendation["ai_enabled"]) is not bool or type(recommendation["volatility_met"]) is not bool
        or not isinstance(names, list) or len(names) != 2 or not all(isinstance(name, str) and name for name in names)
    ):
        raise ValueError("配置快照的標的、權重或模型資料無效。")
    for label in ("您的投資組合", "一般參考配置"):
        for metric in ("預期年化報酬", "預估年化波動"):
            if not _finite_number(recommendation["metrics"][label][metric]):
                raise ValueError("配置快照的統計資料無效。")
    if "signal_percentiles" in recommendation:
        signals = recommendation["signal_percentiles"]
        if (not isinstance(signals, dict) or set(signals) != set(symbols)
                or any(not _finite_number(value) or not 0 <= value <= 1 for value in signals.values())):
            raise ValueError("配置快照的模型排名無效。")
    if "training_periods" in recommendation:
        periods = recommendation["training_periods"]
        if type(periods) is not int or not MIN_MONTHLY_TRAINING_PERIODS <= periods <= MAX_MONTHLY_TRAINING_PERIODS:
            raise ValueError("配置快照的訓練期數無效。")
    for field in ("saved_at", "as_of", "market_updated_at", "market_last_observation"):
        timestamp = datetime.fromisoformat(recommendation[field])
        if field in ("saved_at", "market_updated_at") and timestamp.tzinfo is None:
            raise ValueError("配置快照的更新時間缺少時區。")
    for field in ("regime", "fallback", "market_source"):
        if not isinstance(recommendation[field], str):
            raise ValueError("配置快照的文字欄位無效。")
    view = data["personal_view"]
    if view is not None:
        # Older snapshots stored a single [ticker, excess, confidence] row.
        rows = [view] if view and isinstance(view[0], str) else view
        if not isinstance(rows, list) or not rows:
            raise ValueError("配置快照的個人觀點設定無效。")
        restored, seen = [], set()
        for ticker, excess, confidence in rows:
            if (ticker not in symbols or ticker in seen or not _finite_number(excess) or not _finite_number(confidence)
                    or not -1.0 <= excess <= 1.0 or not 0 < confidence < 1):
                raise ValueError("配置快照的個人觀點設定無效。")
            seen.add(ticker)
            restored.append((ticker, excess, confidence))
        view = tuple(restored)
    recommendation["model_names"] = tuple(names)
    cycle = data["decision_cycle"]
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", cycle):
        raise ValueError("配置快照的決策月份無效。")
    return AdviceRecord(data["kyc_id"], symbols, view, cycle, recommendation)


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"紀錄含有無效數值 {value}。")


def load_records(path: Path) -> tuple[KYCRecord, AdviceRecord | None]:
    """Restore typed records without recalculating a profile or contacting its API."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        if data["version"] != SCHEMA_VERSION:
            raise ValueError("紀錄格式版本不相容。")
        kyc = _restore_kyc(data["kyc"])
        advice = _restore_advice(data["advice"], kyc) if data["advice"] is not None else None
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("本機健檢或配置紀錄已損毀，或格式不相容。請重新產生紀錄。") from error
    return kyc, advice
