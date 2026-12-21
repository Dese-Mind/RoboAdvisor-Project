"""個人 AI 投顧的市場狀態、危機、交易成本及 BL 參數壓力測試。

風險與報酬率以小數表示。資料以同幣別和原回測交易日曆為準。
執行 python stress_test_engine.py 可用合成行情驗證，無須網路。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from backtest_engine import BacktestResult, STRATEGIES
from ml_bl_engine import TRADING_DAYS, _cash_index

SEED = 42
REGIMES = ("低波動平穩期", "高波動震盪期", "顯著下跌修正期")
DEFAULT_TAUS = (0.02, 0.05, 0.10, 0.15)
FloatArray = NDArray[np.float64]
RiskFreeRate = float | pd.Series


@dataclass(frozen=True)
class CrisisResult:
    """固定權重的危機情境估計。

    VaR 與 CVaR 為期末損失率。drawdown_p95 為各模擬路徑最大回撤幅度
    的第 95 百分位。covariance 為年化目標共變異數。
    """

    horizon_days: int
    simulations: int
    base_volatility: float
    stressed_volatility: float
    max_volatility: float
    var_95: float
    cvar_95: float
    drawdown_p95: float
    covariance: pd.DataFrame

    @property
    def passed(self) -> bool:
        """比較年化壓力波動與 KYC 波動上限。"""
        return self.stressed_volatility <= self.max_volatility + 1e-12

    @property
    def status(self) -> str:
        """提供適合 UI 顯示的風險判定。"""
        return "通過 ✅" if self.passed else "警示 ⚠️"


def _nav_with_baseline(result: BacktestResult, initial_cash: float) -> pd.DataFrame:
    """回傳補入基準日初始本金的三策略淨值。"""
    nav = result.nav.loc[:, list(STRATEGIES)].astype(float)
    if (nav.empty or not isinstance(nav.index, pd.DatetimeIndex) or nav.index.hasnans
            or not nav.index.is_unique or not nav.index.is_monotonic_increasing
            or result.initial_date >= nav.index[0] or not math.isfinite(initial_cash)
            or initial_cash <= 0 or not np.isfinite(nav).all().all() or (nav <= 0).any().any()):
        raise ValueError("需要遞增、無重複日期的正淨值、有效基準日及初始本金。")
    baseline = pd.DataFrame(initial_cash, index=[result.initial_date], columns=nav.columns)
    return pd.concat([baseline, nav])


def _rf_returns(index: pd.DatetimeIndex, rate: RiskFreeRate) -> pd.Series:
    """沿用回測引擎的曆日計息與前日利率約定。"""
    return _cash_index(index, rate).pct_change(fill_method=None).iloc[1:]


def _sharpe(returns: pd.DataFrame, rf: pd.Series) -> pd.Series:
    excess = returns.sub(rf, axis=0)
    volatility = excess.std(ddof=1)
    return math.sqrt(TRADING_DAYS) * excess.mean() / volatility.where(volatility > 0)


def _annual_return(daily: pd.DataFrame) -> pd.Series:
    """將樣本日的幾何平均報酬換算為 252 日報酬。"""
    return np.expm1(np.log1p(daily).mean() * TRADING_DAYS)


def regime_performance_breakdown(
    result: BacktestResult, *, initial_cash: float, risk_free_rate: RiskFreeRate = 0.04,
    volatility_window: int = 21, drawdown_threshold: float = 0.10,
) -> pd.DataFrame:
    """以決策時可知的基準狀態分類，回傳各區間的條件年化績效。

    t 日狀態使用 t−1 日已知的基準回撤與滾動波動，波動門檻為更早的
    累積中位數。前日回撤已達門檻時優先歸入修正期。尚無波動門檻且
    未達修正條件的交易日不參與比較。樣本數少於兩日的波動及 Sharpe 為 NaN。
    """
    if type(volatility_window) is not int or volatility_window < 2 or not 0 < drawdown_threshold < 1:
        raise ValueError("波動視窗至少兩日，回撤門檻須介於 0 與 1。")
    nav = _nav_with_baseline(result, initial_cash)
    daily = nav.pct_change(fill_method=None).iloc[1:]
    rf = _rf_returns(nav.index, risk_free_rate)
    vol = daily["Benchmark"].rolling(volatility_window).std()
    previous_vol = vol.shift(1)
    previous_cutoff = vol.shift(2).expanding().median()
    previous_drawdown = (nav["Benchmark"] / nav["Benchmark"].cummax() - 1).shift(1).reindex(daily.index)
    labels = pd.Series(pd.NA, index=daily.index, dtype="string")
    known = previous_vol.notna() & previous_cutoff.notna()
    labels.loc[known & (previous_vol <= previous_cutoff)] = REGIMES[0]
    labels.loc[known & (previous_vol > previous_cutoff)] = REGIMES[1]
    labels.loc[previous_drawdown <= -drawdown_threshold] = REGIMES[2]

    tables: dict[str, pd.DataFrame] = {}
    for regime in REGIMES:
        selection = daily.loc[labels.eq(regime).fillna(False)]
        tables[regime] = pd.DataFrame({
            "days": len(selection), "annual_return": _annual_return(selection),
            "annual_volatility": selection.std(ddof=1) * math.sqrt(TRADING_DAYS),
            "sharpe": _sharpe(selection, rf.reindex(selection.index)),
        })
    return pd.concat(tables, names=["regime", "strategy"])


def _shock_covariance(
    base: FloatArray, risky: NDArray[np.bool_], vol_multiplier: float, risk_correlation: float,
) -> FloatArray:
    """重設風險資產相關性，必要時等比例縮小跨群組相關以維持正定。"""
    sigma = np.sqrt(np.diag(base))
    correlation = base / np.outer(sigma, sigma)
    stressed = correlation.copy()
    stressed[np.ix_(risky, risky)] = risk_correlation
    np.fill_diagonal(stressed, 1.0)
    if np.linalg.eigvalsh(stressed)[0] <= 1e-10:
        cross = np.ix_(risky, ~risky)
        lower, upper = 0.0, 1.0
        original = correlation[cross]
        for _ in range(48):
            factor = (lower + upper) / 2
            stressed[cross], stressed[np.ix_(~risky, risky)] = factor * original, factor * original.T
            if np.linalg.eigvalsh(stressed)[0] > 1e-10:
                lower = factor
            else:
                upper = factor
        stressed[cross], stressed[np.ix_(~risky, risky)] = lower * original, lower * original.T
    sigma[risky] *= vol_multiplier
    return stressed * np.outer(sigma, sigma)


def crisis_correlation_stress(
    asset_returns: pd.DataFrame, weights: pd.Series, risky_assets: Sequence[str], *,
    max_volatility: float, horizon_days: int = 63, block_days: int = 10,
    simulations: int = 5_000, volatility_multiplier: float = 1.8,
    risk_correlation: float = 0.85, annual_risky_drift: float = -0.35,
    random_state: int = SEED,
) -> CrisisResult:
    """以危機共變異數映射歷史殘差，再進行連續日移動區塊 bootstrap。

    風險資產的波動預設乘 1.8，兩兩相關設為 0.85，並施加 -35% 年化
    算術漂移。防禦資產情境漂移為零。輸入為截至估計日的每日簡單資產報酬。
    固定權重按日重新平衡，不扣費。CVaR 取最差 5% 路徑損失的平均，
    最大回撤包含基準淨值 1，以同一路徑的高點到谷底計算。
    """
    if (type(horizon_days) is not int or type(block_days) is not int or type(simulations) is not int
            or not 1 <= block_days <= horizon_days <= 2520 or simulations < 20
            or not 0 <= max_volatility <= 1 or not 0 <= risk_correlation < 1
            or not math.isfinite(volatility_multiplier) or volatility_multiplier < 1
            or not -1 <= annual_risky_drift <= 0):
        raise ValueError("請檢查危機期限、區塊、模擬數與壓力參數。")
    columns = asset_returns.columns
    if (len(columns) < 2 or not columns.is_unique or not weights.index.is_unique
            or set(columns) != set(weights.index) or not set(risky_assets).issubset(columns)
            or not asset_returns.index.is_monotonic_increasing or not asset_returns.index.is_unique):
        raise ValueError("資產報酬、權重與風險資產須對齊，且報酬索引須遞增且不重複。")
    w = weights.reindex(columns).to_numpy(dtype=float)
    if not np.isfinite(w).all() or (w < -1e-8).any() or not math.isclose(float(w.sum()), 1.0, abs_tol=1e-8):
        raise ValueError("危機情境需要非負、總和為 1 的配置權重。")
    w = np.maximum(w, 0.0)
    w /= w.sum()
    samples = asset_returns.to_numpy(dtype=float)
    if len(samples) < max(block_days, len(columns) + 1) or not np.isfinite(samples).all() or (samples <= -1).any():
        raise ValueError("需要足夠且完整的日報酬，每筆報酬須大於 -100%。")
    residuals = samples - samples.mean(axis=0)
    base = (residuals.T @ residuals) / (len(samples) - 1)
    base_values, base_vectors = np.linalg.eigh(base)
    if base_values[0] <= max(float(base_values[-1]) * 1e-12, 0.0):
        raise ValueError("歷史共變異數不可逆，請延長行情或移除價格固定／高度重複的標的。")
    risky = np.asarray(columns.isin(risky_assets), dtype=bool)
    stressed = _shock_covariance(base, risky, volatility_multiplier, risk_correlation)
    values, vectors = np.linalg.eigh(stressed)
    whiten = (base_vectors * (1 / np.sqrt(base_values))) @ base_vectors.T
    recolor = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    portfolio_daily = residuals @ (whiten @ recolor @ w)
    portfolio_daily += float(w[risky].sum()) * annual_risky_drift / TRADING_DAYS
    if (portfolio_daily <= -1).any():
        raise ValueError("情境的投組日報酬低於 -100%，請調整壓力參數。")
    log_daily = np.log1p(portfolio_daily)
    rng = np.random.default_rng(random_state)
    blocks = math.ceil(horizon_days / block_days)
    losses = np.empty(simulations)
    drawdowns = np.empty(simulations)
    offsets = np.arange(block_days)
    # 固定批次大小控制長區間與大量模擬的記憶體使用。
    for start in range(0, simulations, 512):
        stop = min(start + 512, simulations)
        starts = rng.integers(0, len(samples) - block_days + 1, size=(stop - start, blocks))
        indices = (starts[:, :, None] + offsets).reshape(stop - start, -1)[:, :horizon_days]
        paths = np.cumsum(log_daily[indices], axis=1)
        peaks = np.maximum.accumulate(np.maximum(paths, 0.0), axis=1)
        losses[start:stop] = -np.expm1(paths[:, -1])
        drawdowns[start:stop] = -np.expm1(paths - peaks).min(axis=1)

    tail_count = math.ceil(simulations / 20)
    tail = np.partition(losses, simulations - tail_count)[-tail_count:]
    return CrisisResult(
        horizon_days, simulations, math.sqrt(float(w @ base @ w) * TRADING_DAYS),
        math.sqrt(float(w @ stressed @ w) * TRADING_DAYS), max_volatility,
        float(np.quantile(losses, 0.95)), float(tail.mean()),
        float(np.quantile(drawdowns, 0.95)),
        pd.DataFrame(stressed * TRADING_DAYS, index=columns, columns=columns),
    )



def transaction_cost_multiplier_stress(
    result: BacktestResult, *, initial_cash: float, risk_free_rate: RiskFreeRate = 0.04,
    scenario_bps: Sequence[float] = (15.0, 30.0, 50.0),
    gross_returns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """以每日毛報酬和固定成交比例重算費率，含首筆建倉費用。

    毛報酬以當日淨值加回實付費用，再除以前日淨值推得。各情境採同一
    成交金額／前日淨值比例，不模擬重新下單或成交量改變。
    回傳實際基準費率及指定費率的 CAGR、Sharpe 和各自的策略排名。
    """
    nav = _nav_with_baseline(result, initial_cash)
    previous = nav.shift(1).iloc[1:]
    daily = nav.pct_change(fill_method=None).iloc[1:]
    trades = result.trades
    required = {"timestamp", "strategy", "trade_value", "transaction_cost"}
    if not required.issubset(trades.columns):
        raise ValueError("帳本缺少日期、策略、成交金額或手續費。")
    stamps = pd.to_datetime(trades["timestamp"], errors="raise")
    if not stamps.isin(daily.index).all() or not trades["strategy"].isin(STRATEGIES).all():
        raise ValueError("帳本日期或策略與淨值不符。")
    amounts = trades[["trade_value", "transaction_cost"]].astype(float)
    if (not np.isfinite(amounts).all().all() or (amounts < 0).any().any()
            or (amounts["transaction_cost"] > amounts["trade_value"]).any()):
        raise ValueError("帳本成交金額與手續費須為有限、非負數值，費用不得大於成交金額。")
    amounts = amounts.assign(timestamp=stamps, strategy=trades["strategy"])

    def daily_total(column: str) -> pd.DataFrame:
        if amounts.empty:
            return pd.DataFrame(0.0, index=daily.index, columns=daily.columns)
        return amounts.groupby(["timestamp", "strategy"])[column].sum().unstack(
            fill_value=0.0,
        ).reindex(index=daily.index, columns=daily.columns, fill_value=0.0)

    notionals = daily_total("trade_value")
    paid = daily_total("transaction_cost")
    inferred = daily + paid / previous
    gross = inferred if gross_returns is None else gross_returns.reindex(index=daily.index, columns=daily.columns)
    if not np.allclose(gross, inferred, atol=1e-10, rtol=1e-8):
        raise ValueError("毛報酬無法與原回測淨值和帳本費用對帳。")
    total = float(notionals.to_numpy().sum())
    base_rate = float(paid.to_numpy().sum()) / total if total > 0 else 0.0
    rates = sorted({*map(float, scenario_bps), round(base_rate * 10_000, 10)})
    if any(not 0 <= bps < 10_000 for bps in rates):
        raise ValueError("單邊費率須介於 0（含）與 10,000（不含）bps。")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    rf = _rf_returns(nav.index, risk_free_rate)
    tables = {}
    uniform_fees = np.allclose(paid, notionals * base_rate, atol=1e-8, rtol=1e-9)
    for bps in rates:
        baseline = uniform_fees and math.isclose(bps / 10_000, base_rate, abs_tol=1e-14)
        net = daily if baseline else gross - notionals / previous * (bps / 10_000)
        if (net <= -1).any().any():
            raise ValueError(f"{bps:g} bps 情境產生至少一日淨報酬不高於 -100%。")
        cagr = (nav.iloc[-1] / initial_cash) ** (1 / years) - 1 if baseline else (
            np.expm1(np.log1p(net).sum() / years)
        )
        sharpe = _sharpe(net, rf)
        tables[bps] = pd.DataFrame({
            "net_cagr": cagr, "net_sharpe": sharpe, "baseline": baseline,
            "cagr_rank": cagr.rank(ascending=False, method="min").astype("Int64"),
            "sharpe_rank": sharpe.rank(ascending=False, method="min").astype("Int64"),
        })
    return pd.concat(tables, names=["one_way_bps", "strategy"])


def parameter_plateau_check(
    run_with_tau: Callable[[float], BacktestResult], *, taus: Sequence[float] = DEFAULT_TAUS,
    baseline_tau: float | None = None, baseline_result: BacktestResult | None = None,
) -> pd.DataFrame:
    """重跑各 τ 樣本外回測，回傳 AI-BL 的 Sharpe、負值最大回撤及差值。

    回呼須只改 τ，固定資料、KYC、成本、頻率、整合模式與 random_state=42。
    可提供現成的基準回測。預設以 0.05 為差值基準，若網格不含則採最小 τ。
    """
    grid = sorted({float(tau) for tau in taus})
    if not grid or any(not math.isfinite(tau) or tau <= 0 for tau in grid):
        raise ValueError("τ 網格須至少包含一個有限正數。")
    if (baseline_result is None) != (baseline_tau is None):
        raise ValueError("baseline_tau 與 baseline_result 須同時提供。")
    if baseline_tau is not None and (not math.isfinite(baseline_tau) or baseline_tau <= 0):
        raise ValueError("baseline_tau 須為有限正數。")
    reference_tau = baseline_tau if baseline_tau is not None else (0.05 if 0.05 in grid else grid[0])
    reference = baseline_result if baseline_result is not None else run_with_tau(reference_tau)
    columns = ["sharpe", "max_drawdown"]
    reference_metrics = reference.metrics.loc["KYC ML-BL", columns]
    rows = {}
    for tau in grid:
        result = reference if tau == reference_tau else run_with_tau(tau)
        if result.initial_date != reference.initial_date or not result.nav.index.equals(reference.nav.index):
            raise ValueError("τ 網格的交易日曆不同，無法公平比較。")
        controls = ["Benchmark", "KYC MVO"]
        if not result.nav[controls].equals(reference.nav[controls]):
            raise ValueError("基準與 MVO 的淨值在 τ 網格中改變，請確認只調整了 τ。")
        rows[tau] = result.metrics.loc["KYC ML-BL", columns]
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("tau")
    table["sharpe_delta"] = table["sharpe"] - reference_metrics["sharpe"]
    table["drawdown_delta"] = table["max_drawdown"] - reference_metrics["max_drawdown"]
    table["reference_tau"] = reference_tau
    return table


def main() -> int:
    """以固定合成行情比較三策略並核對危機重現、成本基準及 τ 網格。"""
    from backtest_engine import BacktestConfig, _offline_data, run_backtest
    from ml_bl_engine import AssetClass, EngineConfig, _demo_policies

    closes, _, volume = _offline_data()
    profile = _demo_policies()["紅燈保守客"]
    rf = 0.04
    config = BacktestConfig(model=EngineConfig(
        frequency="Q", training_periods=10, calibration_periods=6, prefer_xgboost=False,
    ))

    def backtest_for_tau(tau: float) -> BacktestResult:
        return run_backtest(
            closes, profile, volume=volume, risk_free_rate=rf,
            asset_classes={"BIL": AssetClass.CASH}, single_asset_caps={"BIL": 0.70},
            config=replace(config, model=replace(config.model, tau=tau)),
        )

    baseline = backtest_for_tau(config.model.tau)
    target = baseline.target_weights.xs("KYC ML-BL", level="strategy").iloc[-1]
    returns = closes.loc[:target.name].pct_change(fill_method=None).dropna().tail(252)
    risky = ["SPY", "QQQ", "IWM", "VNQ"]
    crisis = crisis_correlation_stress(returns, target, risky, max_volatility=0.08)
    repeat = crisis_correlation_stress(returns, target, risky, max_volatility=0.08)
    assert (crisis.var_95, crisis.cvar_95, crisis.drawdown_p95) == (
        repeat.var_95, repeat.cvar_95, repeat.drawdown_p95,
    )
    assert crisis.cvar_95 >= crisis.var_95
    risky_cov = crisis.covariance.loc[risky, risky].to_numpy()
    risky_std = np.sqrt(np.diag(risky_cov))
    np.testing.assert_allclose(risky_cov / np.outer(risky_std, risky_std), 0.15 * np.eye(len(risky)) + 0.85)

    regime = regime_performance_breakdown(baseline, initial_cash=config.initial_cash, risk_free_rate=rf)
    costs = transaction_cost_multiplier_stress(baseline, initial_cash=config.initial_cash, risk_free_rate=rf)
    pd.testing.assert_series_equal(costs.loc[15.0, "net_cagr"], baseline.metrics["cagr"], check_names=False)
    pd.testing.assert_series_equal(costs.loc[15.0, "net_sharpe"], baseline.metrics["sharpe"], check_names=False)
    assert (costs.loc[50.0, "net_cagr"] <= costs.loc[30.0, "net_cagr"]).all()
    plateau = parameter_plateau_check(backtest_for_tau, baseline_tau=config.model.tau, baseline_result=baseline)
    assert plateau.loc[config.model.tau, "sharpe_delta"] == 0
    print("\n市場狀態績效\n" + regime.round(4).to_string())
    print(f"\n{crisis.horizon_days} 交易日危機情境｜{crisis.status}｜VaR {crisis.var_95:.2%}｜"
          f"CVaR {crisis.cvar_95:.2%}｜最大回撤 P95 {crisis.drawdown_p95:.2%}")
    print(f"壓力年化波動 {crisis.stressed_volatility:.2%}｜KYC 上限 {crisis.max_volatility:.2%}")
    print("\n交易成本壓測\n" + costs.round(4).to_string())
    print("\nBL 參數鄰域\n" + plateau.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

