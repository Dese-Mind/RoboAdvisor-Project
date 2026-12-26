"""雙通道 ML、波動狀態相依 Black–Litterman 與個人化資產配置。

Python 3.10+。使用月末或季末收盤後可取得的資料，權重供下一交易時段執行。
價格須為同幣別、含息還原收盤價。歷史策略檢驗須自行提供當時可投資的標的名單。
執行 python ml_bl_engine.py 下載 Yahoo Finance 歷史資料。
執行 python ml_bl_engine.py --offline 以固定種子的合成行情測試。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from functools import lru_cache
import math
import sys
from typing import Literal, Protocol, TypeAlias
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from threadpoolctl import threadpool_limits

from config import (
    AssetClass as AssetClass, BOND_PROXIES, DEFAULT_ASSETS as DEFAULT_TICKERS,
    DEFAULT_ASSET_CLASSES as DEFAULT_ASSET_CLASSES, DEFAULT_HISTORY_YEARS,
    DEFAULT_INTEGRATION_MODE, DEFAULT_MONTHLY_TRAINING_PERIODS, DEFAULT_RANDOM_SEED, DEFAULT_RISK_FREE_RATE, DEFAULT_TAU,
    EQUITY_PROXIES, KYC_RISK_LIMITS, KYC_VOLATILITY_CAPS, MAX_ASSET_CAPS, MAX_DAILY_PRICE_MOVE, MIN_ASSET_WEIGHT,
    QUOTE_MAX_AGE, RISKY_ASSET_CLASSES, TRADING_DAYS as TRADING_DAYS, asset_class, benchmark_weights,
    default_asset_cap,
)

MARKET_FEATURES = (
    "momentum_1m", "momentum_3m", "momentum_6m", "momentum_12m",
    "volatility_20d", "downside_volatility_20d", "distance_from_52w_high",
)
FUNDAMENTAL_FEATURES = ("excess_trend_6m", "risk_on_3m", "price_zscore_252d", "volume_change_20d")
FloatArray: TypeAlias = NDArray[np.float64]
Frequency: TypeAlias = Literal["M", "Q"]
IntegrationMode: TypeAlias = Literal["regime", "equal", "market", "fundamental"]
Regime: TypeAlias = Literal["Low Vol", "High Vol"]
AllocationStatus: TypeAlias = Literal[
    "optimal", "minimum_volatility", "weight_constraints_infeasible", "solver_failed",
]


class ProfileLike(Protocol):
    """結構式介面，接受專案的 InvestorProfile 或同欄位物件。"""

    @property
    def risk_aversion_A(self) -> float: ...

    @property
    def traffic_light(self) -> str | Enum: ...

    @property
    def constraints(self) -> object: ...


@dataclass(frozen=True)
class EngineConfig:
    """視窗皆以再平衡期數計算，唯共變異數視窗使用日報酬筆數。"""

    frequency: Frequency = "M"
    training_periods: int = DEFAULT_MONTHLY_TRAINING_PERIODS
    calibration_periods: int = 20
    min_calibration_periods: int = 4
    covariance_days: int = TRADING_DAYS
    delta_market: float = 2.5
    tau: float = DEFAULT_TAU
    random_state: int = DEFAULT_RANDOM_SEED
    prefer_xgboost: bool = True
    integration_mode: IntegrationMode = DEFAULT_INTEGRATION_MODE

    def __post_init__(self) -> None:
        if self.frequency not in ("M", "Q"):
            raise ValueError("frequency 須為 M（月）或 Q（季）。")
        if self.integration_mode not in ("regime", "equal", "market", "fundamental"):
            raise ValueError("integration_mode 須為 regime、equal、market 或 fundamental。")
        windows = (self.training_periods, self.calibration_periods, self.min_calibration_periods, self.covariance_days)
        if any(type(window) is not int for window in windows):
            raise ValueError("視窗須為整數。")
        if self.training_periods < 2 or self.covariance_days < 20:
            raise ValueError("訓練窗至少兩期，共變異數窗至少 20 日。")
        if not 2 <= self.min_calibration_periods <= self.calibration_periods:
            raise ValueError("校準最少期數須介於 2 與校準視窗之間。")
        if not all(math.isfinite(value) and value > 0 for value in (self.delta_market, self.tau)):
            raise ValueError("delta_market 與 tau 須為有限正數。")

    @property
    def periods_per_year(self) -> int:
        """月頻為 12，季頻為 4。"""
        return 12 if self.frequency == "M" else 4


def required_history_months(config: EngineConfig) -> int:
    """Include the feature lookback, rolling training and calibration windows."""
    months_per_period = 12 // config.periods_per_year
    return max(DEFAULT_HISTORY_YEARS * 12,
               12 + (config.training_periods + config.calibration_periods + 2) * months_per_period + 2)


@dataclass(frozen=True)
class ViewSet:
    """BL 觀點。P 的列為觀點、欄為資產，Q 與 Omega 使用相同觀點列順序。

    Q 單位為年化超額報酬（小數），Omega 為這些年化觀點的誤差共變異數。
    """

    P: pd.DataFrame
    Q: FloatArray
    omega: FloatArray


@dataclass(frozen=True)
class Calibration:
    """pooled OLS 結果。截距、斜率及殘差方差原始尺度為單一再平衡期。"""

    views: ViewSet
    alpha_period: float
    beta_period: float
    residual_variance_period: float
    abs_return_cap_period: float
    periods: int
    observations: int


@dataclass(frozen=True)
class MarketEstimate:
    """與個人 KYC 無關的市場估計，可供多份投資組合共用。"""

    as_of: pd.Timestamp
    last_price_date: pd.Timestamp
    regime: Regime
    benchmark_volatility: float
    volatility_cutoff: float | None
    risk_on_proxy: str
    model_names: tuple[str, str]
    signals: pd.DataFrame
    calibration: Calibration | None
    covariance: pd.DataFrame
    market_weights: pd.Series
    prior: pd.Series
    posterior: pd.Series


@dataclass(frozen=True)
class Allocation:
    """權重、約束狀態及 KYC 再平衡帶。線性權重條件矛盾時 weights 為 None。"""

    weights: pd.Series | None
    annual_volatility: float | None
    annual_expected_excess_return: float | None
    risky_weight: float | None
    defensive_weight: float | None
    volatility_limit: float
    volatility_limit_met: bool
    traffic_light: str
    rebalance_band: float | None
    status: AllocationStatus
    message: str


@dataclass(frozen=True)
class _Panel:
    features: pd.DataFrame
    targets: pd.DataFrame
    realized_at: pd.Series
    volatility: pd.Series
    cutoff: pd.Series
    daily_returns: pd.DataFrame
    risk_on_proxy: str


def _daily_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{label}須使用 DatetimeIndex。")
    result = frame.copy()
    result.index = result.index.tz_localize(None).normalize()
    if result.index.hasnans or result.index.has_duplicates or result.columns.has_duplicates:
        raise ValueError(f"{label}含缺漏日期、重複日期或代號。")
    return result.sort_index().astype(float)


def _cash_index(index: pd.DatetimeIndex, rate: float | pd.Series) -> pd.Series:
    """使用前一日已知的年化無風險利率，按實際曆日累計。"""
    if isinstance(rate, pd.Series):
        supplied = _daily_frame(rate.to_frame("rate"), "無風險利率")["rate"].dropna()
        supplied = supplied.loc[:index[-1]]
        if not np.isfinite(supplied).all() or (supplied <= -1).any():
            raise ValueError("無風險利率須為有限且大於 -1 的年化小數。")
        known = supplied.reindex(index, method="ffill")
        if known.isna().any():
            raise ValueError("無風險利率序列須覆蓋首筆價格日期。")
    else:
        if not math.isfinite(rate) or rate <= -1:
            raise ValueError("無風險利率須為有限且大於 -1 的年化小數。")
        known = pd.Series(float(rate), index=index)
    elapsed_days = index.to_series().diff().dt.days
    log_growth = (np.log1p(known.shift(1)) * elapsed_days / 365.25).fillna(0)
    return np.exp(log_growth.cumsum()).rename("cash_index")


def _features(
    prices: pd.DataFrame, volume: pd.DataFrame | None, cash: pd.Series,
    risk_on: pd.Series,
) -> dict[str, pd.DataFrame]:
    daily = prices.pct_change(fill_method=None)
    relative_cash = prices.div(cash, axis=0)
    average = prices.rolling(252).mean()
    dispersion = prices.rolling(252).std()
    features = {
        **{f"momentum_{months}m": prices.pct_change(days, fill_method=None)
           for months, days in ((1, 21), (3, 63), (6, 126), (12, 252))},
        "volatility_20d": daily.rolling(20).std() * np.sqrt(TRADING_DAYS),
        "downside_volatility_20d": np.sqrt(daily.clip(upper=0).pow(2).rolling(20).mean() * TRADING_DAYS),
        "distance_from_52w_high": prices / prices.rolling(252).max() - 1,
        "excess_trend_6m": relative_cash.pct_change(126, fill_method=None),
        "risk_on_3m": pd.DataFrame({ticker: risk_on for ticker in prices.columns}),
        "price_zscore_252d": ((prices - average) / dispersion.where(dispersion > 0)).mask(dispersion == 0, 0),
    }
    if volume is None:
        features["volume_change_20d"] = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    else:
        average_volume = volume.where(np.isfinite(volume) & (volume > 0)).rolling(20, min_periods=10).mean()
        previous = average_volume.shift(20)
        features["volume_change_20d"] = (average_volume / previous - 1).replace([np.inf, -np.inf], np.nan).fillna(0)
    return features


def _prepare_panel(
    prices: pd.DataFrame, volume: pd.DataFrame | None, universe: Sequence[str] | None,
    config: EngineConfig, as_of: str | date | pd.Timestamp | None,
    risk_free_rate: float | pd.Series, equity_proxy: str | None, bond_proxy: str | None,
) -> _Panel:
    closes = _daily_frame(prices, "價格")
    assets = list(closes.columns if universe is None else universe)
    if (len(assets) < 2 or len(assets) != len(set(assets)) or
        any(not isinstance(asset, str) or asset not in closes for asset in assets)):
        raise ValueError("至少需要兩個不同且有價格資料的標的。")
    if closes.empty:
        raise ValueError("價格資料為空。")
    cutoff = closes.index[-1] if as_of is None else pd.Timestamp(as_of).tz_localize(None).normalize()
    closes = closes.loc[:cutoff]
    if closes.empty or pd.isna(cutoff):
        raise ValueError("as_of 以前沒有價格資料。")

    equity = equity_proxy if equity_proxy is not None else next(
        (ticker for ticker in EQUITY_PROXIES if ticker in closes), None,
    )
    bond = bond_proxy if bond_proxy is not None else next(
        (ticker for ticker in BOND_PROXIES if ticker in closes), None,
    )
    anchors = [ticker for ticker in (equity, bond) if ticker is not None]
    if any(ticker not in closes for ticker in anchors) or (equity is not None and equity == bond):
        raise ValueError("請提供有效且相異的股債代理代號。")
    # 共同觀測日估計，缺值與交易中斷不以事後資料回填。
    aligned = closes[list(dict.fromkeys(assets + anchors))]
    aligned = aligned.where(np.isfinite(aligned) & (aligned > 0)).dropna()
    if len(aligned) < 253:
        raise ValueError("至少需要 253 筆有效的共同日價格，才能建立 12 個月特徵。")
    cash = _cash_index(aligned.index, risk_free_rate)
    tradable = aligned[assets]
    daily = tradable.pct_change(fill_method=None)
    equal_daily = daily.mean(axis=1)
    equal_index = (1 + equal_daily.fillna(0)).cumprod()
    equity_index = aligned[equity] if equity is not None else equal_index
    bond_index = aligned[bond] if bond is not None else cash
    ratio = (equity_index / bond_index).pct_change(63, fill_method=None)
    proxy_label = f"{equity or '等權基準'} / {bond or '累積無風險現金'}"
    volumes = None if volume is None else _daily_frame(volume, "成交量").reindex(
        index=tradable.index, columns=assets,
    )
    features = _features(tradable, volumes, cash, ratio)

    # 決策日是曆月底／季底。非交易日採當期最後已知收盤。
    grouped_dates = tradable.index.to_series().groupby(tradable.index.to_period(config.frequency)).last()
    calendar = grouped_dates.index.to_timestamp(how="end").normalize()
    # 資料若只到週五，但所求截止日含該月末週末，仍可使用該期。
    completed = calendar <= cutoff
    decisions = calendar[completed]
    observed = pd.DatetimeIndex(grouped_dates.to_numpy()[completed])
    if len(decisions) < 2:
        raise ValueError("資料不足兩個已完成的再平衡期。")
    expected_periods = pd.period_range(decisions[0], decisions[-1], freq=config.frequency)
    if not decisions.to_period(config.frequency).equals(expected_periods):
        raise ValueError("共同價格資料缺少完整月份或季度。")

    def sampled(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        return frame.loc[observed].set_axis(decisions)

    sampled_prices = sampled(tradable)
    sampled_cash = sampled(cash)
    end_returns = sampled_prices.pct_change(fill_method=None)
    end_excess = end_returns.sub(sampled_cash.pct_change(fill_method=None), axis=0)
    targets = end_excess.shift(-1)
    realized_at = decisions.to_series().shift(-1)
    benchmark = sampled(equal_index).pct_change(fill_method=None)
    window = config.periods_per_year  # 12 個月或 4 季。
    volatility = benchmark.rolling(window).std() * np.sqrt(window)
    historical_median = volatility.shift(1).expanding().median()
    panel_index = pd.MultiIndex.from_product([decisions, assets], names=["as_of", "ticker"])
    stacked = {
        name: pd.Series(sampled(frame).to_numpy().ravel(), index=panel_index)
        for name, frame in features.items()
    }
    return _Panel(pd.DataFrame(stacked), targets, realized_at, volatility, historical_median,
                  daily.dropna(), proxy_label)



@lru_cache(maxsize=1)
def _xgboost_backend() -> tuple[type[Regressor], str] | None:
    try:
        from xgboost import XGBRegressor, __version__
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    return XGBRegressor, __version__


class Regressor(Protocol):
    """兩種樹模型共用的最小介面。"""

    def fit(self, X: FloatArray, y: FloatArray) -> object: ...

    def predict(self, X: FloatArray) -> FloatArray: ...


def _ensemble(
    training: FloatArray, target: FloatArray, current: FloatArray, config: EngineConfig,
) -> tuple[FloatArray, tuple[str, str]]:
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    backend = _xgboost_backend() if config.prefer_xgboost else None
    seed = config.random_state
    if backend is None:
        booster: Regressor = GradientBoostingRegressor(
            n_estimators=65, max_depth=2, learning_rate=0.05, random_state=seed,
        )
        booster_package = f"scikit-learn {sklearn_version}"
    else:
        boost, version = backend
        booster = boost(n_estimators=65, max_depth=2, learning_rate=0.05, random_state=seed,
                        n_jobs=1, tree_method="hist", verbosity=0)
        booster_package = f"XGBoost {version}"
    forest = RandomForestRegressor(
        n_estimators=64, max_depth=4, min_samples_leaf=4, random_state=seed, n_jobs=1,
    )
    booster.fit(training, target)
    forest.fit(training, target)
    combined = 0.5 * booster.predict(current) + 0.5 * forest.predict(current)
    if not np.isfinite(combined).all():
        raise ValueError("模型輸出包含無效數值。")
    return combined, (
        f"{type(booster).__name__} ({booster_package})",
        f"{type(forest).__name__} (scikit-learn {sklearn_version})",
    )


def _rolling_signals(
    panel: _Panel, config: EngineConfig, *, first_date: pd.Timestamp | None = None,
) -> tuple[dict[pd.Timestamp, pd.DataFrame], tuple[str, str]]:
    dates = panel.targets.index
    observations: dict[pd.Timestamp, pd.DataFrame] = {}
    names = ("", "")
    first = len(dates) - 1 if first_date is None else dates.get_loc(first_date)
    for i in range(max(config.training_periods, first - config.calibration_periods), len(dates)):
        # 最早的校準樣本也由獨立的歷史視窗預測，沒有樣本內預測。
        current_date = dates[i]
        start = dates[i - config.training_periods]
        end = dates[i - 1]
        training = panel.features.loc[start:end]
        target = panel.targets.loc[start:end].to_numpy().ravel()
        if not (panel.realized_at.loc[start:end] <= current_date).all():
            raise RuntimeError("滾動訓練包含尚未結算的標籤。")
        if not np.isfinite(training.to_numpy()).all() or not np.isfinite(target).all():
            continue
        volatility = panel.volatility.loc[current_date]
        if not np.isfinite(volatility):
            continue
        current = panel.features.loc[current_date]
        if not np.isfinite(current.to_numpy()).all():
            continue
        cutoff = panel.cutoff.loc[current_date]
        high_volatility = pd.notna(cutoff) and volatility > cutoff
        fundamental_weight = {
            "regime": 0.70 if high_volatility else 0.30,
            "equal": 0.50, "market": 0.0, "fundamental": 1.0,
        }[config.integration_mode]
        raw_market, names = _ensemble(
            training[list(MARKET_FEATURES)].to_numpy(), target,
            current[list(MARKET_FEATURES)].to_numpy(), config,
        )
        raw_fundamental, _ = _ensemble(
            training[list(FUNDAMENTAL_FEATURES)].to_numpy(), target,
            current[list(FUNDAMENTAL_FEATURES)].to_numpy(), config,
        )
        market = pd.Series(raw_market, index=current.index).rank(method="average", pct=True)
        fundamental = pd.Series(raw_fundamental, index=current.index).rank(method="average", pct=True)
        integrated = ((1 - fundamental_weight) * market + fundamental_weight * fundamental).rank(
            method="average", pct=True,
        )
        observations[current_date] = pd.DataFrame({
            "market_prediction_period": raw_market, "fundamental_prediction_period": raw_fundamental,
            "S_market": market, "S_fundamental": fundamental,
            "S_integrated": integrated, "Z": 2 * integrated - 1,
        }, index=current.index)
    return observations, names


def _calibrate(
    panel: _Panel, signals: dict[pd.Timestamp, pd.DataFrame], as_of: pd.Timestamp, config: EngineConfig,
) -> Calibration:
    eligible = [when for when in signals if when < as_of and panel.realized_at.loc[when] <= as_of]
    eligible = eligible[-config.calibration_periods:]
    if len(eligible) < config.min_calibration_periods:
        raise ValueError(
            f"已結算的樣本外訊號只有 {len(eligible)} 期，校準至少需 {config.min_calibration_periods} 期。"
            "請延長歷史資料或調整再平衡頻率及視窗。"
        )
    z_history = np.concatenate([signals[when]["Z"].to_numpy() for when in eligible])
    realized = panel.targets.loc[eligible].to_numpy().ravel()
    X = np.column_stack((np.ones(len(z_history)), z_history))
    if np.ptp(z_history) <= 1e-12:
        # 同分排名沒有可辨識的斜率，只估計截距。
        X = X[:, :1]
        alpha, beta = float(realized.mean()), 0.0
        residual = realized - alpha
    else:
        coefficients, *_ = np.linalg.lstsq(X, realized, rcond=None)
        alpha, beta = map(float, coefficients)
        residual = realized - X @ coefficients
    residual_variance = float(residual @ residual / (len(realized) - X.shape[1]))
    cap = float(np.quantile(np.abs(realized), 0.99))
    current_z = signals[as_of]["Z"]
    design = np.column_stack((np.ones(len(current_z)), current_z))[:, :X.shape[1]]
    gram_inverse = np.linalg.pinv(X.T @ X, hermitian=True)
    leverage = np.einsum("ij,jk,ik->i", design, gram_inverse, design).clip(min=0)
    scale = config.periods_per_year
    # 對單期觀點本身乘 k，因此其估計誤差方差乘 k²。
    Q = np.clip(beta * current_z.to_numpy(), -cap, cap) * scale
    omega = np.diag(np.maximum(residual_variance * (1 + leverage) * scale**2, 1e-12))
    P = pd.DataFrame(np.eye(len(current_z)), index=current_z.index, columns=current_z.index)
    return Calibration(ViewSet(P, Q, omega), alpha, beta, residual_variance, cap,
                       len(eligible), len(realized))


def _positive_covariance(covariance: pd.DataFrame) -> FloatArray:
    if not covariance.index.is_unique or not covariance.index.equals(covariance.columns) or covariance.empty:
        raise ValueError("共變異數的資產列、欄須一一對齊且不得重複。")
    matrix = covariance.to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("共變異數須是有限的對稱矩陣。")
    minimum_eigenvalue = float(np.linalg.eigvalsh(matrix)[0])
    if minimum_eigenvalue < -1e-10:
        raise ValueError("共變異數須為半正定矩陣。")
    return (matrix + matrix.T) / 2 + np.eye(len(matrix)) * max(0.0, -minimum_eigenvalue)


def black_litterman_posterior(
    prior: pd.Series, covariance: pd.DataFrame, ml_views: ViewSet,
    user_views: ViewSet | None = None, *, tau: float = DEFAULT_TAU,
) -> pd.Series:
    """堆疊獨立的 ML 與主觀觀點，以 BL 公式求年化後驗超額報酬。"""
    matrix = _positive_covariance(covariance)
    assets = covariance.columns
    if not math.isfinite(tau) or tau <= 0 or not prior.index.is_unique or set(prior.index) != set(assets):
        raise ValueError("tau 須為正數，且市場先驗須與共變異數資產對齊。")
    pi = prior.reindex(assets).to_numpy(dtype=float)
    if not np.isfinite(pi).all():
        raise ValueError("市場先驗須為有限數值。")
    equations = []
    forecasts = []
    errors = []
    for view in (ml_views,) if user_views is None else (ml_views, user_views):
        if not view.P.columns.is_unique or not set(view.P.columns).issubset(assets):
            raise ValueError("P 含重複或未知的標的。")
        p = view.P.reindex(columns=assets, fill_value=0).to_numpy(dtype=float)
        q = np.asarray(view.Q, dtype=float)
        omega = np.asarray(view.omega, dtype=float)
        rows = len(p)
        if rows == 0 or q.shape != (rows,) or omega.shape != (rows, rows):
            raise ValueError("P、Q、Omega 的觀點維度不一致。")
        if not all(np.isfinite(item).all() for item in (p, q, omega)):
            raise ValueError("BL 觀點須為有限數值。")
        if not np.allclose(omega, omega.T, rtol=1e-10, atol=1e-12) or np.linalg.eigvalsh(omega)[0] <= 0:
            raise ValueError("Omega 須為對稱正定矩陣。")
        equations.append(p)
        forecasts.append(q)
        errors.append(omega)
    P = np.vstack(equations)
    Q = np.concatenate(forecasts)
    omega = np.zeros((len(Q), len(Q)))
    first = 0
    for block in errors:
        last = first + len(block)
        omega[first:last, first:last] = block
        first = last
    scaled_covariance = tau * matrix
    cross = scaled_covariance @ P.T
    posterior = pi + cross @ np.linalg.solve(P @ cross + omega, Q - P @ pi)
    return pd.Series(posterior, index=assets, name="BL 年化後驗超額報酬")


def estimate_market(
    prices: pd.DataFrame, *, volume: pd.DataFrame | None = None, universe: Sequence[str] | None = None,
    risk_free_rate: float | pd.Series = DEFAULT_RISK_FREE_RATE,
    market_weights: Mapping[str, float] | pd.Series | None = None,
    equity_proxy: str | None = None, bond_proxy: str | None = None, user_views: ViewSet | None = None,
    as_of: str | date | pd.Timestamp | None = None, config: EngineConfig = EngineConfig(),
    use_ml: bool = True,
) -> MarketEstimate:
    """以最近完成的月／季末估計市場。as_of 後的輸入資料不參與模型。

    prices 可包含股債代理，使用 universe 排除只作為特徵的代理資產。市場權重
    由呼叫端提供該期已知值，未提供時使用共用資產類別預算。
    """
    panel = _prepare_panel(prices, volume, universe, config, as_of, risk_free_rate, equity_proxy, bond_proxy)
    current_date = panel.targets.index[-1]
    signals, models = _rolling_signals(panel, config) if use_ml else ({}, ("未啟用", "未啟用"))
    return _estimate_from_panel(panel, current_date, signals, models, market_weights, user_views, config,
                                use_ml=use_ml)


def estimate_market_history(
    prices: pd.DataFrame, decision_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex, *,
    volume: pd.DataFrame | None = None, universe: Sequence[str] | None = None,
    risk_free_rate: float | pd.Series = DEFAULT_RISK_FREE_RATE,
    market_weights: Mapping[str, float] | pd.Series | None = None,
    equity_proxy: str | None = None, bond_proxy: str | None = None, config: EngineConfig = EngineConfig(),
    allow_shorter_history: bool = False,
) -> dict[pd.Timestamp, MarketEstimate]:
    """批次估計指定的月／季末交易日，依實際交易日索引，可重用樣本外預測。

    decision_dates 須為交易日曆上的月／季末最後一個交易日。價格可以包含其他日期。
    特徵在取樣日前向後看，模型、校準及共變異數在每個決策點獨立截斷。
    allow_shorter_history 為 True 時，可略過資料不足的開頭決策日；
    一旦開始回測，之後的估計錯誤仍會明確回報。
    """
    sessions = pd.DatetimeIndex(decision_dates).tz_localize(None).normalize()
    if sessions.empty or sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("決策日期須為非空、遞增且不重複的交易日。")
    labels = sessions.to_period(config.frequency).to_timestamp(how="end").normalize()
    if not labels.is_unique:
        raise ValueError("同一再平衡期僅能指定一個月／季末決策日。")
    closes = _daily_frame(prices, "價格")
    # 實際行情只留到最後指定交易日，曆日標籤可落在非交易日。
    try:
        panel = _prepare_panel(closes.loc[:sessions[-1]], volume, universe, config, labels[-1],
                               risk_free_rate, equity_proxy, bond_proxy)
    except ValueError as error:
        if not allow_shorter_history:
            raise
        raise ValueError(f"無法準備回測所需行情：{error} 請更換歷史較長的標的或使用合成行情。") from error
    if not labels.isin(panel.targets.index).all():
        raise ValueError("共同價格資料未涵蓋所有指定決策期。")
    signals, models = _rolling_signals(panel, config, first_date=labels[0])
    estimates = {}
    for session, label in zip(sessions, labels):
        # A shorter backtest may start only after the features, training window,
        # settled out-of-sample calibration and covariance history are available.
        # Once started, missing later estimates remain errors rather than gaps.
        if allow_shorter_history and not estimates:
            settled = sum(when < label and panel.realized_at.loc[when] <= label for when in signals)
            if (label not in signals or settled < config.min_calibration_periods
                    or len(panel.daily_returns.loc[:label]) < config.covariance_days):
                continue
        try:
            estimate = _estimate_from_panel(panel, label, signals, models, market_weights, None, config)
        except ValueError as exc:
            raise ValueError(f"{session.date()} 市場估計失敗：{exc}") from exc
        if estimate.last_price_date != session:
            raise ValueError(f"{session.date()} 必須為該期最後一個共同交易日，且有完整價格。")
        estimates[session] = estimate
    if not estimates:
        raise ValueError("所選回測期間內沒有足夠的共同歷史資料完成模型訓練與校準。"
                         "請縮短模型訓練期間、更換歷史較長的標的，或使用合成行情示範。")
    return estimates


def _estimate_from_panel(
    panel: _Panel, current_date: pd.Timestamp, signals: dict[pd.Timestamp, pd.DataFrame],
    models: tuple[str, str], market_weights: Mapping[str, float] | pd.Series | None,
    user_views: ViewSet | None, config: EngineConfig, *, use_ml: bool = True,
) -> MarketEstimate:
    from sklearn.covariance import LedoitWolf

    if use_ml and current_date not in signals:
        raise ValueError("最近月／季末的共同資料不足以訓練雙通道模型。"
                         "請縮短模型訓練期間、更換歷史較長的標的，或使用合成行情示範。")
    calibration = _calibrate(panel, signals, current_date, config) if use_ml else None
    daily = panel.daily_returns.loc[:current_date].tail(config.covariance_days)
    if len(daily) < config.covariance_days:
        raise ValueError("有效日報酬不足以估計指定的共變異數視窗。")
    assets = daily.columns
    sigma = LedoitWolf().fit(daily.to_numpy()).covariance_ * TRADING_DAYS
    covariance = pd.DataFrame(sigma, index=assets, columns=assets)
    weights = resolve_market_weights(assets, market_weights)
    prior = (config.delta_market * covariance @ weights).rename("市場先驗年化超額報酬")
    posterior = (black_litterman_posterior(prior, covariance, calibration.views, user_views, tau=config.tau)
                 if calibration is not None else prior.copy())
    volatility = float(panel.volatility.loc[current_date])
    cutoff = panel.cutoff.loc[current_date]
    threshold = float(cutoff) if pd.notna(cutoff) else None
    regime: Regime = "High Vol" if threshold is not None and volatility > threshold else "Low Vol"
    return MarketEstimate(current_date, daily.index[-1], regime, volatility, threshold,
                          panel.risk_on_proxy, models, signals[current_date] if use_ml else pd.DataFrame(), calibration,
                          covariance, weights, prior, posterior)



@dataclass(frozen=True)
class _Policy:
    risk_aversion: float
    risky_cap: float
    defensive_floor: float
    volatility_cap: float
    rebalance_band: float | None
    traffic_light: str


def _read_policy(profile: ProfileLike | Mapping[str, object]) -> _Policy:
    def get(source: object, name: str) -> object:
        return source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)

    def fraction(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer)):
            raise ValueError(f"KYC {name} 須為小數。")
        answer = float(value)
        if not math.isfinite(answer) or not 0 <= answer <= 1:
            raise ValueError(f"KYC {name} 須介於 0 與 1。")
        return answer

    raw_aversion = get(profile, "risk_aversion_A")
    if isinstance(raw_aversion, bool) or not isinstance(raw_aversion, (float, int, np.floating, np.integer)):
        raise ValueError("KYC risk_aversion_A 須為 1 至 10 的數值。")
    aversion = float(raw_aversion)
    if not math.isfinite(aversion) or not 1 <= aversion <= 10:
        raise ValueError("KYC risk_aversion_A 須為 1 至 10 的數值。")
    light = get(profile, "traffic_light")
    color = light.value if isinstance(light, Enum) else light
    if not isinstance(color, str) or color.lower() not in {"red", "yellow", "green"}:
        raise ValueError("KYC traffic_light 須為 red、yellow 或 green。")
    constraints = get(profile, "constraints")
    cap = get(constraints, "max_volatility")
    annual_cap = get(constraints, "max_annual_volatility")
    if cap is not None and annual_cap is not None and cap != annual_cap:
        raise ValueError("KYC 提供了彼此不同的波動上限。")
    band = get(constraints, "rebalance_band")
    volatility = fraction(annual_cap if cap is None else cap, "max_volatility")
    return _Policy(
        aversion, fraction(get(constraints, "max_risky_weight"), "max_risky_weight"),
        fraction(get(constraints, "min_defensive_weight"), "min_defensive_weight"),
        volatility, None if band is None else fraction(band, "rebalance_band"), color.lower(),
    )


def resolve_market_weights(
    assets: Sequence[str] | pd.Index, supplied: Mapping[str, float] | pd.Series | None = None,
    *, asset_classes: Mapping[str, AssetClass | str] | None = None,
) -> pd.Series:
    """Resolve the shared benchmark, or validate and align an explicit benchmark."""
    if supplied is None:
        return pd.Series(benchmark_weights(list(assets), asset_classes), dtype=float, name="市場權重")
    weights = pd.Series(supplied, dtype=float)
    if not weights.index.is_unique or set(weights.index) != set(assets):
        raise ValueError("市場權重須涵蓋全部可投資資產且不能重複。")
    weights = weights.reindex(assets).rename("市場權重")
    total = float(weights.sum())
    if not np.isfinite(weights).all() or (weights < 0).any() or not math.isfinite(total) or total <= 0:
        raise ValueError("市場權重須為非負有限數值，且總和須為正。")
    return weights / total


def optimize_portfolio(
    expected_excess: pd.Series, covariance: pd.DataFrame, profile: ProfileLike | Mapping[str, object],
    *, asset_classes: Mapping[str, AssetClass | str] | None = None,
    single_asset_caps: Mapping[str, float] | None = None,
) -> Allocation:
    """求解年化均值–變異數效用，必要時回傳滿足權重條件的最低波動解。

    線性權重條件矛盾時，以狀態和 None 權重表達無法配置。
    股與 REIT 歸為高風險，債券、現金、黃金歸為防禦。
    單檔上下限與可覆寫的分類上限由共用設定提供。
    """
    policy = _read_policy(profile)
    matrix = _positive_covariance(covariance)
    assets = covariance.columns
    if not expected_excess.index.is_unique or set(assets) != set(expected_excess.index):
        raise ValueError("預期報酬與共變異數資產須對齊。")
    expected = expected_excess.reindex(assets).to_numpy(dtype=float)
    if not np.isfinite(expected).all():
        raise ValueError("預期報酬須為有限數值。")
    kinds = [asset_class(ticker, asset_classes) for ticker in assets]
    risky = np.array([kind in RISKY_ASSET_CLASSES for kind in kinds], dtype=float)
    defensive = 1 - risky
    overrides = {} if single_asset_caps is None else single_asset_caps
    if set(overrides).difference(assets):
        raise ValueError("單檔上限包含未知的標的。")
    caps = np.array([overrides.get(ticker, default_asset_cap(ticker, kind))
                     for ticker, kind in zip(assets, kinds)], dtype=float)
    maximums = np.array([MAX_ASSET_CAPS[kind] for kind in kinds])
    if not np.isfinite(caps).all() or (caps < MIN_ASSET_WEIGHT).any() or (caps > maximums + 1e-12).any():
        raise ValueError("單檔上限須為非負數，且不得超過資產分類上限。")

    def allocation(status: AllocationStatus, message: str, weights: FloatArray | None = None) -> Allocation:
        """附上實際波動、群組權重與是否達標。"""
        if weights is None:
            return Allocation(None, None, None, None, None, policy.volatility_cap, False,
                              policy.traffic_light, policy.rebalance_band, status, message)
        weights = np.maximum(weights, MIN_ASSET_WEIGHT)
        weights = weights / weights.sum()
        volatility = math.sqrt(max(variance(weights), 0))
        return Allocation(pd.Series(weights, index=assets, name="權重"), volatility, float(weights @ expected),
                          float(weights @ risky), float(weights @ defensive), policy.volatility_cap,
                          volatility <= policy.volatility_cap + tolerance, policy.traffic_light,
                          policy.rebalance_band, status, message)

    tolerance = 1e-8
    ones = np.ones(len(assets))
    # 兩群組互補，兩條限制可合併為更嚴格的高風險上限。
    risky_limit = min(policy.risky_cap, 1 - policy.defensive_floor)
    bounds = [(MIN_ASSET_WEIGHT, cap) for cap in caps]
    if caps.sum() < 1 - tolerance or caps @ defensive < 1 - risky_limit - tolerance:
        return allocation("weight_constraints_infeasible", "資產單檔上限與風險群組條件無法構成滿倉組合。")
    from scipy.optimize import linprog, minimize

    linear = linprog(np.zeros(len(assets)), A_ub=[risky], b_ub=[risky_limit],
                     A_eq=[ones], b_eq=[1.0], bounds=bounds, method="highs")
    if linear.status == 2:
        return allocation("weight_constraints_infeasible", "資產池與線性權重條件無法構成滿倉組合。")
    if not linear.success:
        return allocation("solver_failed", f"可行權重求解未完成（{linear.message}）。")

    def variance(weights: FloatArray) -> float:
        return float(weights @ matrix @ weights)

    def weight_constraints_met(weights: FloatArray) -> bool:
        return bool(
            np.isfinite(weights).all() and abs(ones @ weights - 1) <= tolerance
            and (weights >= MIN_ASSET_WEIGHT - tolerance).all() and (weights <= caps + tolerance).all()
            and risky @ weights <= risky_limit + tolerance
        )

    def volatility_met(weights: FloatArray) -> bool:
        return math.sqrt(max(variance(weights), 0.0)) <= policy.volatility_cap + tolerance

    restrictions = [
        {"type": "eq", "fun": lambda w: ones @ w - 1, "jac": lambda _w: ones},
        {"type": "ineq", "fun": lambda w: risky_limit - risky @ w, "jac": lambda _w: -risky},
    ]
    options = {"maxiter": 500, "ftol": 1e-12}
    minimum = minimize(variance, linear.x, jac=lambda w: 2 * matrix @ w, bounds=bounds,
                       constraints=restrictions, method="SLSQP", options=options)
    if not minimum.success or not weight_constraints_met(minimum.x):
        return allocation("solver_failed", f"最低波動求解未取得可驗證的解（{minimum.message}）。")
    if not volatility_met(minimum.x):
        return allocation("minimum_volatility", "波動上限低於可達最低波動，回傳仍符合權重條件的最低波動組合。",
                          minimum.x)

    risk_aversion = policy.risk_aversion
    max_variance = policy.volatility_cap**2
    restrictions.append({
        "type": "ineq", "fun": lambda w: max_variance - variance(w), "jac": lambda w: -2 * matrix @ w,
    })
    solution = minimize(
        lambda w: risk_aversion * variance(w) / 2 - w @ expected, minimum.x,
        jac=lambda w: risk_aversion * matrix @ w - expected, bounds=bounds,
        constraints=restrictions, method="SLSQP", options=options,
    )
    if not solution.success or not weight_constraints_met(solution.x) or not volatility_met(solution.x):
        return allocation("minimum_volatility", "效用求解未得到符合限制的解，回傳最低波動組合。", minimum.x)
    return allocation("optimal", "已求得符合全部限制的最大效用配置。", solution.x)


def estimate_allocation(
    prices: pd.DataFrame, profile: ProfileLike | Mapping[str, object], *,
    volume: pd.DataFrame | None, as_of: pd.Timestamp, config: EngineConfig = EngineConfig(),
    use_ml: bool = True,
    personal_view: tuple[str, float, float] | tuple[tuple[str, float, float], ...] | None = None,
) -> tuple[MarketEstimate, Allocation]:
    """Use the same market window, benchmark and KYC solver in both interfaces."""
    start = as_of - pd.DateOffset(months=required_history_months(config))
    prices = prices.loc[start:as_of]
    volume = None if volume is None else volume.reindex(prices.index)
    with threadpool_limits(limits=1):
        market = estimate_market(prices, volume=volume, as_of=as_of, config=config, use_ml=use_ml)
        expected = market.posterior if use_ml else market.prior
        if personal_view is not None:
            if not personal_view:
                raise ValueError("個人觀點不可為空。")
            views = (personal_view,) if isinstance(personal_view[0], str) else personal_view
            p = pd.DataFrame(0.0, index=range(len(views)), columns=market.covariance.columns)
            forecasts, noise_values, seen = [], [], set()
            for index, (ticker, annual_excess, confidence) in enumerate(views):
                if (ticker not in market.covariance.columns or ticker in seen
                        or not math.isfinite(annual_excess) or not math.isfinite(confidence)
                        or not 0 < confidence < 1):
                    raise ValueError("個人觀點須使用資產池內不同的標的，報酬須為有限數值，信心水準須介於 0 與 100% 之間。")
                seen.add(ticker)
                p.loc[index, ticker] = 1.0
                forecasts.append(annual_excess)
                noise = config.tau * market.covariance.loc[ticker, ticker] * (1 - confidence) / confidence
                noise_values.append(max(noise, 1e-12))
            view = ViewSet(p, np.array(forecasts), np.diag(noise_values))
            ml_views = market.calibration.views if market.calibration is not None else view
            expected = black_litterman_posterior(
                market.prior, market.covariance, ml_views, view if use_ml else None, tau=config.tau,
            )
        allocation = optimize_portfolio(expected, market.covariance, profile)
    return market, allocation


def latest_us_data_cutoff() -> pd.Timestamp:
    """Use today after the US session has closed, otherwise yesterday."""
    now = datetime.now(ZoneInfo("America/New_York"))
    return pd.Timestamp(now.date() if now.hour >= 18 else now.date() - timedelta(days=1))


YAHOO_SOURCE = "Yahoo Finance"
SYNTHETIC_SOURCE = "固定種子合成行情"


class MarketDataError(ValueError):
    pass


@dataclass(frozen=True)
class MarketSnapshot:
    close: pd.DataFrame
    open: pd.DataFrame
    volume: pd.DataFrame
    cutoff: pd.Timestamp
    source: str
    updated_at: str


@lru_cache(maxsize=256)
def _currency(symbol: str) -> tuple[str, float]:
    """Return the trading currency and price-unit multiplier from Yahoo metadata."""
    import yfinance as yf

    try:
        currency = yf.Ticker(symbol).get_info().get("currency")
    except Exception as error:
        raise MarketDataError(f"無法確認 {symbol} 的交易幣別，請稍後重試。") from error
    if not isinstance(currency, str) or not currency:
        raise MarketDataError(f"無法確認 {symbol} 的交易幣別，請稍後重試。")
    if currency == "GBp":
        return "GBP", 0.01
    if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        raise MarketDataError(f"{symbol} 的交易幣別 {currency} 無法辨識。")
    return currency.upper(), 1.0


def _exchange_rates(currency: str, start: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Read units of USD per unit of currency for historical conversion."""
    import yfinance as yf

    symbol = f"{currency}USD=X"
    try:
        raw = yf.download(symbol, start=(start - pd.Timedelta(days=10)).date().isoformat(),
                          end=(cutoff + pd.Timedelta(days=1)).date().isoformat(),
                          auto_adjust=True, progress=False, threads=False, timeout=20, keepna=True)
    except Exception as error:
        raise MarketDataError(f"無法下載 {currency} 兌美元匯率。") from error
    if raw is None or raw.empty or "Close" not in raw:
        raise MarketDataError(f"缺少 {currency} 兌美元匯率。")
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.xs(symbol, axis=1, level=-1)
    rates = raw.loc[:, ["Close"]].apply(pd.to_numeric, errors="coerce")
    rates.index = pd.DatetimeIndex(rates.index).tz_localize(None).normalize()
    rates = rates.sort_index().dropna()
    if rates.empty or rates.index.has_duplicates or not np.isfinite(rates.to_numpy()).all() or (rates <= 0).any().any():
        raise MarketDataError(f"{currency} 兌美元匯率無效。")
    return rates


def _rates_on_dates(rates: pd.DataFrame, dates: pd.DatetimeIndex, currency: str) -> pd.DataFrame:
    positions = rates.index.get_indexer(dates, method="pad")
    if (positions < 0).any():
        raise MarketDataError(f"缺少 {currency} 的歷史匯率。")
    selected = rates.iloc[positions].copy()
    if ((dates - selected.index) > pd.Timedelta(days=5)).any():
        raise MarketDataError(f"{currency} 的歷史匯率過期。")
    selected.index = dates
    return selected


def validate_daily_prices(
    frame: pd.DataFrame, symbols: Sequence[str], *, source: str, field: str,
) -> pd.DataFrame:
    """Reject incomplete, invalid or abnormally moving daily price series."""
    label = f"{source} {field}"
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise MarketDataError(f"{label}的日期無效。")
    prices = frame.copy()
    prices.index = prices.index.tz_localize(None).normalize()
    if prices.index.has_duplicates or prices.columns.has_duplicates:
        raise MarketDataError(f"{label}含重複的日期或標的。")
    missing = [symbol for symbol in symbols if symbol not in prices or prices[symbol].isna().all()]
    if missing:
        raise MarketDataError(f"{label}缺少行情的標的：{'、'.join(missing)}。")
    prices = prices.loc[:, list(symbols)].sort_index().apply(pd.to_numeric, errors="coerce")
    invalid = prices.isna() | ~np.isfinite(prices) | prices.le(0)
    moves = prices.where(~invalid).pct_change(fill_method=None)
    unusual = moves.abs().gt(MAX_DAILY_PRICE_MOVE + 1e-12)
    details = []
    for symbol in symbols:
        if invalid[symbol].any():
            first = invalid.index[invalid[symbol]][0]
            details.append(f"{symbol} {first.date()} 缺值、非有限值或價格不為正")
        if unusual[symbol].any():
            first = unusual.index[unusual[symbol]][0]
            details.append(f"{symbol} {first.date()} 單日變動 {moves.at[first, symbol]:+.1%}")
    if details:
        raise MarketDataError(f"{label}檢核失敗：{'；'.join(details)}。")
    return prices


def market_snapshot(
    close: pd.DataFrame, opens: pd.DataFrame, volume: pd.DataFrame, symbols: Sequence[str],
    cutoff: pd.Timestamp, source: str, *, require_open: bool,
) -> MarketSnapshot:
    close = validate_daily_prices(close, symbols, source=source, field="收盤價")
    if require_open:
        opens = validate_daily_prices(opens.reindex(close.index), symbols, source=source, field="開盤價")
    else:
        opens = opens.reindex(index=close.index, columns=close.columns)
    volume = volume.reindex(index=close.index, columns=close.columns)
    return MarketSnapshot(close, opens, volume, cutoff, source, datetime.now(timezone.utc).isoformat())


def download_market_snapshot(
    tickers: Sequence[str], start: pd.Timestamp, cutoff: pd.Timestamp,
    *, require_open: bool = False, warmup_before: pd.Timestamp | None = None,
) -> MarketSnapshot:
    """Download and validate adjusted data through the inclusive cutoff."""
    import yfinance as yf
    from yfinance.exceptions import YFException

    symbols = list(tickers)
    if len(symbols) < 2 or len(symbols) != len(set(symbols)):
        raise ValueError("請提供至少兩個不重複的 Yahoo 代號。")
    histories, rates_cache = {}, {}
    for symbol in symbols:
        try:
            history = yf.Ticker(symbol).history(
                start=start.date().isoformat(), end=(cutoff + pd.Timedelta(days=1)).date().isoformat(),
                auto_adjust=True, keepna=False, timeout=20,
            )
        except (OSError, RuntimeError, ValueError, YFException) as error:
            raise MarketDataError(f"{YAHOO_SOURCE} 無法下載 {symbol} 行情。") from error
        if history is None or history.empty or "Close" not in history:
            raise MarketDataError(f"{YAHOO_SOURCE} 未回傳 {symbol} 的收盤價。")
        history = history.copy()
        history.index = pd.DatetimeIndex(history.index).tz_localize(None).normalize()
        history = history.sort_index().loc[start:cutoff]
        if history.empty:
            raise MarketDataError(f"{symbol} 在指定期間沒有行情。")
        if history.index.has_duplicates:
            raise MarketDataError(f"{symbol} 行情日期重複。")
        history["Close"] = pd.to_numeric(history["Close"], errors="coerce")
        validate_daily_prices(history[["Close"]].rename(columns={"Close": symbol}), [symbol],
                              source=YAHOO_SOURCE, field="收盤價")
        currency, multiplier = _currency(symbol)
        if warmup_before is not None and history.index[0] > warmup_before:
            raise MarketDataError(f"{symbol} 缺少必要的歷史行情。")
        if currency != "USD":
            if currency not in rates_cache:
                rates_cache[currency] = _exchange_rates(currency, start, cutoff)
            # The previous FX close is available before markets open and avoids using
            # a later same-day FX close in historical decisions.
            rates = _rates_on_dates(rates_cache[currency], history.index - pd.Timedelta(days=1), currency)
            history["Close"] = history["Close"].to_numpy() * rates["Close"].to_numpy() * multiplier
            if "Open" in history:
                history["Open"] = history["Open"].to_numpy() * rates["Close"].to_numpy() * multiplier
        else:
            history["Close"] *= multiplier
            if "Open" in history:
                history["Open"] *= multiplier
        histories[symbol] = history
    close = pd.concat({symbol: histories[symbol]["Close"] for symbol in symbols}, axis=1)
    common = close.dropna().index
    if common.empty:
        raise MarketDataError("各標的沒有共同交易日。")
    common_gaps = common.to_series().diff()
    if (common_gaps > pd.Timedelta(days=14)).any():
        raise MarketDataError("共同交易日中斷超過 14 天，請確認資料是否完整。")
    if (cutoff - common[-1]) > pd.Timedelta(days=7):
        raise MarketDataError(f"共同行情停在 {common[-1].date()}，請檢查標的是否停牌或資料延遲。")
    for symbol, history in histories.items():
        gaps = history.index.to_series().diff()
        if (gaps > pd.Timedelta(days=14)).any():
            raise MarketDataError(f"{symbol} 的行情中斷超過 14 天，請確認是否停牌或資料不完整。")
    close = close.loc[common]
    opens = pd.concat({symbol: histories[symbol].get("Open", pd.Series(dtype=float)) for symbol in symbols}, axis=1).reindex(common)
    volume = pd.concat({symbol: histories[symbol].get("Volume", pd.Series(dtype=float)) for symbol in symbols}, axis=1).reindex(common)
    return market_snapshot(close, opens, volume, symbols, cutoff, YAHOO_SOURCE, require_open=require_open)


def download_adjusted_market_data(
    tickers: Sequence[str], start: pd.Timestamp, cutoff: pd.Timestamp,
    *, require_open: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return validated prices and volume for callers that do not need provenance."""
    snapshot = download_market_snapshot(tickers, start, cutoff, require_open=require_open)
    return snapshot.close, snapshot.open, snapshot.volume


@dataclass(frozen=True)
class LiveQuotes:
    prices: dict[str, float]
    times: dict[str, str]
    updated_at: str
    source: str = YAHOO_SOURCE
    currencies: dict[str, str] | None = None

    def check_freshness(self) -> None:
        now = datetime.now(timezone.utc)
        for ticker, value in self.times.items():
            timestamp = datetime.fromisoformat(value)
            if not timedelta(0) <= now - timestamp <= QUOTE_MAX_AGE:
                raise MarketDataError(f"{ticker} 報價超過五分鐘或時間異常，請更新報價。")


def download_live_quotes(symbols: Sequence[str]) -> LiveQuotes:
    """Check unadjusted quotes against the preceding US session's close."""
    import yfinance as yf
    from yfinance.exceptions import YFException

    prices: dict[str, float] = {}
    times: dict[str, str] = {}
    currencies: dict[str, str] = {}
    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        try:
            daily = ticker.history(period="10d", interval="1d", auto_adjust=False, keepna=True, timeout=15)
            bars = ticker.history(period="1d", interval="1m", auto_adjust=False, keepna=True, timeout=15)
        except (OSError, RuntimeError, ValueError, YFException) as error:
            raise MarketDataError(f"{YAHOO_SOURCE} 無法更新 {symbol} 的報價。") from error
        if bars.empty or "Close" not in bars:
            raise MarketDataError(f"{YAHOO_SOURCE} 缺少 {symbol} 的即時報價。")
        bar = bars["Close"].sort_index()
        stamp = pd.Timestamp(bar.index[-1])
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise MarketDataError(f"{symbol} 的報價時間或時區無效。")
        now = datetime.now(timezone.utc)
        if not timedelta(0) <= now - stamp.to_pydatetime() <= QUOTE_MAX_AGE:
            raise MarketDataError(f"{symbol} 報價超過五分鐘或時間異常，請於有新報價時更新。")
        value = float(pd.to_numeric(bar.iloc[-1], errors="coerce"))
        if not math.isfinite(value) or value <= 0:
            raise MarketDataError(f"{symbol} 最新報價缺值、非有限值或價格不為正。")
        session = stamp.tz_convert("America/New_York").date()
        if daily.empty or "Close" not in daily:
            raise MarketDataError(f"{symbol} 缺少前一交易日收盤價，無法檢查當日價格變動。")
        daily.index = daily.index.tz_localize(None).normalize()
        daily = daily.sort_index()
        previous_sessions = daily.loc[:pd.Timestamp(session) - pd.Timedelta(days=1)]
        checked = validate_daily_prices(
            previous_sessions[["Close"]].rename(columns={"Close": symbol}),
            [symbol], source=YAHOO_SOURCE, field="近期收盤價",
        )
        if session - checked.index[-1].date() > timedelta(days=7):
            raise MarketDataError(f"{symbol} 的前收盤價日期過早，無法檢查當日價格變動。")
        move = value / float(checked[symbol].iloc[-1]) - 1
        if abs(move) > MAX_DAILY_PRICE_MOVE + 1e-12:
            raise MarketDataError(f"{symbol} 即時報價較上一交易日收盤變動 {move:+.1%}，已超過熔斷門檻。")
        currency, multiplier = _currency(symbol)
        currencies[symbol] = currency
        if currency != "USD":
            fx_symbol = f"{currency}USD=X"
            try:
                fx_bars = yf.Ticker(fx_symbol).history(period="1d", interval="1m", auto_adjust=False, timeout=15)
                if fx_bars.empty or "Close" not in fx_bars:
                    raise ValueError("缺少匯率")
                fx = pd.to_numeric(fx_bars["Close"], errors="coerce").dropna().sort_index()
                fx_stamp = pd.Timestamp(fx.index[-1])
                if fx_stamp.tzinfo is None or not timedelta(0) <= now - fx_stamp.to_pydatetime() <= QUOTE_MAX_AGE:
                    raise ValueError("匯率時間已過期")
                fx_value = float(fx.iloc[-1])
                if not math.isfinite(fx_value) or fx_value <= 0:
                    raise ValueError("匯率無效")
            except (OSError, RuntimeError, ValueError, IndexError, YFException) as error:
                raise MarketDataError(f"無法取得有效的 {currency} 兌美元即時匯率。") from error
            value *= fx_value * multiplier
            stamp = min(stamp, fx_stamp)
        else:
            value *= multiplier
        prices[symbol] = value
        times[symbol] = stamp.tz_convert("Asia/Taipei").isoformat()
    quotes = LiveQuotes(prices, times, datetime.now(timezone.utc).isoformat(), currencies=currencies)
    quotes.check_freshness()
    return quotes


def download_yahoo_history(
    tickers: Sequence[str] = DEFAULT_TICKERS, *, years: int = DEFAULT_HISTORY_YEARS, end: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """下載含息還原收盤價和成交量，end 為 Yahoo 的不含當日上限。"""
    if type(years) is not int or years < 1:
        raise ValueError("下載年數須為正整數。")
    last = pd.Timestamp(date.today() if end is None else end)
    cutoff = last - pd.Timedelta(days=1)
    snapshot = download_market_snapshot(
        tickers, last - pd.DateOffset(years=years), cutoff,
        warmup_before=cutoff - pd.DateOffset(years=DEFAULT_HISTORY_YEARS),
    )
    return snapshot.close, snapshot.volume


def _synthetic_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(610)
    dates = pd.bdate_range("2019-01-02", "2025-01-31")
    n = len(dates)
    volatility = np.resize(np.repeat([0.008, 0.016, 0.005, 0.019], 130), n)
    market = rng.normal(size=n) * volatility
    assumptions = {
        "SPY": (1.0, 0.004), "QQQ": (1.2, 0.005), "TLT": (-0.22, 0.006),
        "IEF": (-0.14, 0.003), "GLD": (0.05, 0.007), "VNQ": (0.85, 0.006),
        "SGOV": (0.005, 0.00025),
    }
    exposures, idiosyncratic = np.array([assumptions[ticker] for ticker in DEFAULT_TICKERS]).T
    drift = 0.00018 + 0.00013 * np.sin(np.arange(n)[:, None] / 54 + np.arange(len(exposures)))
    returns = drift + market[:, None] * exposures + rng.normal(size=(n, len(exposures))) * idiosyncratic
    prices = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=dates, columns=DEFAULT_TICKERS)
    volume = pd.DataFrame(rng.lognormal(14, 0.35, prices.shape), index=dates, columns=DEFAULT_TICKERS)
    return prices, volume


def _demo_policies() -> dict[str, dict[str, object]]:
    def constraints(light: str, ability: str) -> dict[str, float]:
        return {**KYC_RISK_LIMITS[light]._asdict(), "max_volatility": KYC_VOLATILITY_CAPS[ability]}

    return {
        "紅燈保守客": {
            "risk_aversion_A": 8.0, "traffic_light": "red",
            "constraints": constraints("Red", "Low"),
        },
        "綠燈積極客": {
            "risk_aversion_A": 2.0, "traffic_light": "green",
            "constraints": constraints("Green", "High"),
        },
    }


def _check_demo(estimate: MarketEstimate, allocations: dict[str, Allocation]) -> None:
    """離線驗證觀點尺寸、權重限制與不可達波動上限的備援。"""
    views = estimate.calibration.views
    assert len(views.Q) == len(DEFAULT_TICKERS)
    assert np.all(np.diag(views.omega) > 0)
    for result in allocations.values():
        assert result.weights is not None
        assert math.isclose(result.weights.sum(), 1, abs_tol=1e-8)
        assert (result.weights >= -1e-8).all()
        assert result.volatility_limit_met
    policy = _demo_policies()["紅燈保守客"]
    constraints = policy["constraints"]
    assert isinstance(constraints, dict)
    constraints["max_volatility"] = 0.0
    fallback = optimize_portfolio(estimate.posterior, estimate.covariance, policy)
    assert fallback.status == "minimum_volatility" and not fallback.volatility_limit_met
    assert fallback.weights is not None and fallback.risky_weight is not None
    assert fallback.risky_weight <= KYC_RISK_LIMITS["Red"].max_risky_weight + 1e-8


def main(argv: Sequence[str] | None = None) -> int:
    """輸出最近一期波動狀態、校準觀點與兩位客戶的配置。"""
    parser = argparse.ArgumentParser(description="雙通道 ML 與個人化 Black–Litterman 投組")
    parser.add_argument("--offline", action="store_true", help="以內建合成行情執行完全離線測試。")
    parser.add_argument("--no-xgboost", action="store_true", help="使用 sklearn GradientBoosting 作為提升模型。")
    args = parser.parse_args(argv)
    config = EngineConfig(prefer_xgboost=not args.no_xgboost)
    try:
        prices, volumes = _synthetic_history() if args.offline else download_yahoo_history()
        estimate = estimate_market(prices, volume=volumes, config=config,
                                   as_of=prices.index[-1] if args.offline else date.today())
        allocations = {
            name: optimize_portfolio(estimate.posterior, estimate.covariance, client)
            for name, client in _demo_policies().items()
        }
        if args.offline:
            _check_demo(estimate, allocations)
    except (ImportError, ValueError, RuntimeError) as error:
        print(f"無法完成估計：{error}", file=sys.stderr)
        if not args.offline:
            print("也可用 python ml_bl_engine.py --offline 執行合成行情範例。", file=sys.stderr)
        return 1

    cutoff = "尚無歷史中位數" if estimate.volatility_cutoff is None else f"{estimate.volatility_cutoff:.2%}"
    print(f"來源 {'合成行情' if args.offline else 'Yahoo Finance'}｜決策日 {estimate.as_of.date()}｜"
          f"收盤資料 {estimate.last_price_date.date()}｜{estimate.regime}｜"
          f"等權基準年化波動 {estimate.benchmark_volatility:.2%}｜歷史中位數 {cutoff}")
    print(f"股債代理 {estimate.risk_on_proxy}｜模型 {' + '.join(estimate.model_names)}｜"
          f"校準 {estimate.calibration.periods} 期、{estimate.calibration.observations} 筆｜"
          f"單期 OLS β {estimate.calibration.beta_period:.4f}")
    view_table = pd.DataFrame({
        "Z": estimate.signals["Z"],
        "年化 Q": estimate.calibration.views.Q,
        "Ω 對角元素": np.diag(estimate.calibration.views.omega),
        "BL 年化超額報酬": estimate.posterior,
    })
    print()
    print(view_table.to_string(formatters={"Z": "{:.3f}".format, "年化 Q": "{:.2%}".format,
                                         "Ω 對角元素": "{:.6f}".format, "BL 年化超額報酬": "{:.2%}".format}))
    weight_table = pd.DataFrame(index=estimate.posterior.index)
    for name, result in allocations.items():
        weight_table[name] = result.weights if result.weights is not None else np.nan
    print()
    print(weight_table.to_string(float_format="{:.2%}".format, na_rep="無解"))
    for name, result in allocations.items():
        risk = "—" if result.annual_volatility is None else f"{result.annual_volatility:.2%}"
        expected = "—" if result.annual_expected_excess_return is None else f"{result.annual_expected_excess_return:.2%}"
        print(f"{name}｜年化波動 {risk}（上限 {result.volatility_limit:.2%}）｜"
              f"預期年化超額報酬 {expected}｜{result.message}")
    return 0 if all(result.weights is not None for result in allocations.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

