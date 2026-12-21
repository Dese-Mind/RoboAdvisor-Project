"""五年逐日回測：市場基準、KYC 歷史 MVO 與 KYC 雙通道 ML–BL。

Python 3.10+，與同目錄的 ml_bl_engine.py 一起使用。所有配置在決策日收盤
後產生，下個交易日才按指定價格成交。以共同交易日曆與固定可投資清單回測。
價格須使用相同幣別及股份基準，輸入資料須為當日可取得版本。模型不會修正
供應商事後修訂、回填資料或以目前成分股回推歷史造成的偏誤。

命令列預設從 Yahoo Finance 下載行情，--offline 使用固定種子的合成資料。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
import math
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from config import (
    AssetClass, BOND_PROXIES, DEFAULT_ASSETS, DEFAULT_BACKTEST_YEARS, DEFAULT_HISTORY_YEARS,
    DEFAULT_INITIAL_CASH, DEFAULT_INTEGRATION_MODE, DEFAULT_RANDOM_SEED as SEED,
    DEFAULT_RISK_FREE_RATE, DEFAULT_TRANSACTION_COST_RATE as TRANSACTION_COST_RATE,
    EQUITY_PROXIES, KYC_RISK_LIMITS, KYC_VOLATILITY_CAPS, TRADING_DAYS, benchmark_weights,
)
from ml_bl_engine import (
    Allocation,
    EngineConfig,
    FloatArray,
    Frequency,
    ProfileLike,
    _cash_index,
    _daily_frame,
    _read_policy,
    download_market_snapshot,
    estimate_market_history,
    optimize_portfolio,
    resolve_market_weights,
)

STRATEGIES = ("Benchmark", "KYC MVO", "KYC ML-BL")
TRADE_COLUMNS = (
    "timestamp", "decision_date", "strategy", "rebalance_reason", "ticker", "action",
    "price", "shares", "trade_value", "transaction_cost", "weight_before", "weight_after",
    "cash_after", "nav_before",
)
DECISION_COLUMNS = (
    "decision_date", "execution_date", "strategy", "rebalance_reason", "max_target_gap",
    "rebalance_band", "allocation_status", "target_annual_volatility", "volatility_limit_met",
    "regime", "trade_count",
)

Execution: TypeAlias = Literal["close", "open", "custom"]
RebalanceReason: TypeAlias = Literal["期初建倉", "定期再平衡", "偏離超過容忍帶"]
Profile: TypeAlias = ProfileLike | Mapping[str, object]
DateInput: TypeAlias = date | str | pd.Timestamp


@dataclass(frozen=True)
class BacktestConfig:
    """回測設定。頻率與整合模式沿用 model 的 EngineConfig。

    三策略使用相同的再平衡偏離門檻、成交方式和費率。band 未指定時採 KYC 值。
    預設月頻模型使用 20 期訓練。季頻可從 10 期訓練、6 期校準開始。
    """

    initial_cash: float = DEFAULT_INITIAL_CASH
    execution: Execution = "close"
    fractional_shares: bool = True
    model: EngineConfig = field(default_factory=EngineConfig)
    rebalance_band: float | None = None
    transaction_cost_rate: float = TRANSACTION_COST_RATE

    def __post_init__(self) -> None:
        """檢查共通執行參數與固定種子。"""
        if not math.isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("initial_cash 須為有限正數。")
        if self.execution not in ("close", "open", "custom"):
            raise ValueError("execution 須為 close、open 或 custom。")
        if self.model.random_state != SEED:
            raise ValueError(f"可重現回測的 random_state 固定為 {SEED}。")
        if self.rebalance_band is not None and not 0 <= self.rebalance_band <= 1:
            raise ValueError("再平衡容忍帶須介於 0 與 1。")
        if not 0 <= self.transaction_cost_rate < 1:
            raise ValueError("單邊交易成本須介於 0（含）與 1（不含）。")


@dataclass(frozen=True)
class BacktestResult:
    """逐日收盤淨值、實際權重、決策目標、成交帳本及策略績效。

    realized_weights 使用 (timestamp, strategy) 索引，含 cash_weight 欄。
    target_weights 使用 (decision_date, strategy) 索引，含未觸發交易的目標。
    decisions 包含所有預定檢查、預定次日成交日與實際成交筆數。
    initial_date 為首個評估交易日之前一交易日，當日基準淨值為初始現金。
    """

    nav: pd.DataFrame
    realized_weights: pd.DataFrame
    target_weights: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame
    metrics: pd.DataFrame
    initial_date: pd.Timestamp


@dataclass
class _Account:
    shares: FloatArray
    cash: float
    previous_target: FloatArray | None = None

    def market_value(self, prices: FloatArray) -> float:
        return self.cash + float(self.shares @ prices)

    def asset_weights(self, prices: FloatArray) -> FloatArray:
        return self.shares * prices / self.market_value(prices)


@dataclass(frozen=True)
class _Order:
    decision_date: pd.Timestamp
    execution_date: pd.Timestamp
    strategy: str
    target: FloatArray
    reason: RebalanceReason
    audit: dict[str, object]


def _timestamp(value: DateInput) -> pd.Timestamp:
    result = pd.Timestamp(value).tz_localize(None).normalize()
    if pd.isna(result):
        raise ValueError("日期不能為 NaT。")
    return result


def _decision_calendar(
    sessions: pd.DatetimeIndex, first: pd.Timestamp, last: pd.Timestamp, frequency: Frequency,
) -> dict[pd.Timestamp, pd.Timestamp]:
    """以交易日曆建立完整月／季末收盤到次一交易日的對應。"""
    periods = sessions.to_period(frequency)
    decisions: dict[pd.Timestamp, pd.Timestamp] = {}
    for idx in range(1, len(sessions)):
        execution_day = sessions[idx]
        if execution_day > last:
            break
        if execution_day >= first and periods[idx - 1] != periods[idx]:
            decisions[sessions[idx - 1]] = execution_day
    return decisions


def _require_prices(prices: pd.DataFrame | pd.Series, label: str) -> None:
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{label}須有完整、有限且為正的價格。")


def _allocation_target(
    allocation: Allocation, day: pd.Timestamp, strategy: str,
) -> FloatArray:
    if allocation.weights is None:
        raise ValueError(f"{day.date()} {strategy} 配置失敗（{allocation.status}）：{allocation.message}")
    return allocation.weights.to_numpy(dtype=float).clip(min=0.0)


def _order_reason(
    account: _Account, weights: FloatArray, target: FloatArray, band: float,
) -> tuple[RebalanceReason | None, float]:
    gap = float(np.max(np.abs(weights - target)))
    if account.previous_target is None:
        return "期初建倉", gap
    if gap <= band + 1e-12:
        return None, gap
    drift = float(np.max(np.abs(weights - account.previous_target)))
    return ("偏離超過容忍帶" if drift > band + 1e-12 else "定期再平衡"), gap


def _execute_order(
    account: _Account, order: _Order, prices: FloatArray, assets: list[str], fractional: bool, fee_rate: float,
) -> list[dict[str, object]]:
    """以成交價格與扣費後淨值定股數，先賣後買，整股模式保留剩餘現金。"""
    nav_before = account.market_value(prices)
    old_values = account.shares * prices
    before_weights = old_values / nav_before
    target = order.target / order.target.sum()

    # 唯一解 N = N_before - fee * sum(abs(N * target - current_values))。
    lower, upper = 0.0, nav_before
    for _ in range(56):
        midpoint = (lower + upper) / 2
        fees = fee_rate * float(np.abs(midpoint * target - old_values).sum())
        if midpoint + fees <= nav_before:
            lower = midpoint
        else:
            upper = midpoint
    desired = lower * target / prices
    if not fractional:
        desired = np.floor(desired)
    delta = desired - account.shares
    threshold = nav_before * 1e-12 if fractional else 0.0
    sellers = np.flatnonzero(delta * prices < -threshold)
    buyers = np.flatnonzero(delta * prices > threshold)
    rows: list[dict[str, object]] = []

    for idx in np.concatenate((sellers, buyers)):
        price = float(prices[idx])
        shares = float(delta[idx])
        if shares < 0:
            amount = -shares * price
            account.cash += amount * (1 - fee_rate)
            action = "SELL"
        else:
            affordable = max(account.cash, 0.0) / (price * (1 + fee_rate))
            shares = min(shares, affordable if fractional else math.floor(affordable))
            amount = shares * price
            if amount <= threshold:
                continue
            account.cash = max(0.0, account.cash - amount * (1 + fee_rate))
            action = "BUY"
        account.shares[idx] += shares
        rows.append({
            "timestamp": order.execution_date, "decision_date": order.decision_date,
            "strategy": order.strategy, "rebalance_reason": order.reason,
            "ticker": assets[idx], "action": action, "price": price, "shares": abs(shares),
            "trade_value": amount, "transaction_cost": amount * fee_rate,
            "weight_before": float(before_weights[idx]), "cash_after": account.cash,
            "nav_before": nav_before,
        })

    final_weights = dict(zip(assets, account.asset_weights(prices).tolist()))
    for row in rows:
        row["weight_after"] = final_weights[str(row["ticker"])]
    account.previous_target = target
    return rows


def compute_performance_metrics(
    nav: pd.DataFrame, trades: pd.DataFrame, *, initial_cash: float, initial_date: DateInput,
    risk_free_rate: float | pd.Series = DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """計算各策略的日淨值績效，輸出小數比率與原幣交易成本。

    初始現金納入報酬及回撤基準。CAGR 與換手率按經過曆年年化。波動、夏普
    和索提諾使用 252 日年化，索提諾分母為所有交易日的負超額報酬均方根。
    單邊換手率以每次買賣金額合計的一半除以成交前淨值，包含期初建倉。
    無法定義的風險比率回傳 NaN。
    """
    baseline = _timestamp(initial_date)
    values = _daily_frame(nav, "淨值")
    if values.empty or not math.isfinite(initial_cash) or initial_cash <= 0 or baseline >= values.index[0]:
        raise ValueError("需要正的初始本金及早於第一筆淨值的基準日期。")
    _require_prices(values, "淨值")
    with_baseline = pd.concat([pd.DataFrame(initial_cash, index=[baseline], columns=values.columns), values])
    daily = with_baseline.pct_change(fill_method=None).iloc[1:]
    cash_index = _cash_index(with_baseline.index, risk_free_rate)
    rf = cash_index.pct_change(fill_method=None).iloc[1:]
    excess = daily.sub(rf, axis=0)
    years = (values.index[-1] - baseline).days / 365.25
    relative_value = values.iloc[-1] / initial_cash
    std_excess = excess.std(ddof=1)
    downside = np.sqrt(excess.clip(upper=0).pow(2).mean())
    mean_excess = excess.mean()
    if trades.empty:
        costs = pd.Series(0.0, index=values.columns)
        turnover = costs.copy()
    else:
        costs = trades.groupby("strategy", sort=False)["transaction_cost"].sum()
        relative_trades = trades["trade_value"] / trades["nav_before"]
        turnover = relative_trades.groupby(trades["strategy"], sort=False).sum() / (2 * years)
    return pd.DataFrame({
        "total_return": relative_value - 1,
        "cagr": relative_value ** (1 / years) - 1,
        "annual_volatility": daily.std(ddof=1) * math.sqrt(TRADING_DAYS),
        "sharpe": mean_excess * math.sqrt(TRADING_DAYS) / std_excess.where(std_excess > 0),
        "sortino": mean_excess * math.sqrt(TRADING_DAYS) / downside.where(downside > 0),
        "max_drawdown": (with_baseline / with_baseline.cummax() - 1).min(),
        "annual_turnover": turnover.reindex(values.columns, fill_value=0.0),
        "total_transaction_cost": costs.reindex(values.columns, fill_value=0.0),
    })



def run_backtest(
    prices: pd.DataFrame, profile: Profile, *,
    volume: pd.DataFrame | None = None,
    execution_prices: pd.DataFrame | None = None,
    market_weights: Mapping[str, float] | pd.Series | None = None,
    universe: Sequence[str] | None = None,
    asset_classes: Mapping[str, AssetClass | str] | None = None,
    single_asset_caps: Mapping[str, float] | None = None,
    equity_proxy: str | None = None,
    bond_proxy: str | None = None,
    risk_free_rate: float | pd.Series = DEFAULT_RISK_FREE_RATE,
    start: DateInput | None = None,
    end: DateInput | None = None,
    config: BacktestConfig = BacktestConfig(),
    allow_shorter_history: bool = False,
) -> BacktestResult:
    """同步回測三策略，提供日淨值、交易與再平衡決策資料。

    prices 是完整共同交易日曆的收盤價，額外欄可供股債代理使用。open 和
    custom 模式須傳入同日期、同股份與幣別基準的 execution_prices，缺價
    的觸發成交日會立即報錯。預設取最近五年已完成的月／季，明確給定
    start 時，從該日或其後第一個月／季初交易日建倉。end 包含當日。
    應事先提供足夠的暖機資料，通常月頻 3–5 年，視窗較長時需要更多。
    allow_shorter_history 為 True 時，若起點暖機不足，從首個合格決策日開始。

    容忍帶比較決策日收盤權重與新目標。觸發時，若相對上次成交目標
    已有超帶的價格漂移則記為「偏離超過容忍帶」，其餘記為「定期再平衡」。
    帳本權重以整批成交前後的成交價計算，現金逐筆更新。閒置現金不計息。
    最佳化限制適用於目標權重。整股剩餘現金與交易後價格變動會影響實際權重。
    """
    closes = _daily_frame(prices, "收盤價")
    assets = list(closes.columns if universe is None else universe)
    if (len(assets) < 2 or len(set(assets)) != len(assets)
            or any(not isinstance(asset, str) or asset not in closes for asset in assets)):
        raise ValueError("universe 須包含至少兩個有收盤價且不重複的標的。")
    if closes.empty:
        raise ValueError("收盤價為空。")
    frequency = config.model.frequency
    if end is None:
        # 排除末尾可能尚未結束的月／季，讓預設期間包含完整的五年再平衡週期。
        final_period = closes.index[-1].to_period(frequency) - 1
        last = final_period.end_time.normalize()
    else:
        last = _timestamp(end)
    first = ((last.to_period(frequency) + 1).start_time - pd.DateOffset(years=DEFAULT_BACKTEST_YEARS)
             if start is None else _timestamp(start))
    sessions = closes.index[closes.index <= last]
    decisions = _decision_calendar(closes.index, first, last, frequency)
    if not decisions:
        raise ValueError("指定期間內沒有可成交的月／季初交易日，請檢查日期及暖機行情。")

    for ticker in (equity_proxy, bond_proxy):
        if ticker is not None and ticker not in closes:
            raise ValueError(f"缺少代理標的 {ticker} 的收盤價。")
    if (not allow_shorter_history and start is None
            and next(iter(decisions.values())).to_period(frequency) != first.to_period(frequency)):
        raise ValueError("行情不足以覆蓋預設的五年回測首期。")
    if market_weights is None and asset_classes is not None:
        market_weights = benchmark_weights(assets, asset_classes)
    weights = resolve_market_weights(assets, market_weights)
    policy = _read_policy(profile)
    band = config.rebalance_band if config.rebalance_band is not None else policy.rebalance_band
    if band is None:
        raise ValueError("請在 KYC 或 BacktestConfig 提供 rebalance_band。")

    with threadpool_limits(limits=1):
        estimates = estimate_market_history(
            closes, list(decisions), volume=volume, universe=assets, risk_free_rate=risk_free_rate,
            market_weights=market_weights, equity_proxy=equity_proxy, bond_proxy=bond_proxy, config=config.model,
            allow_shorter_history=allow_shorter_history,
        )
    decisions = {day: decisions[day] for day in estimates}
    initial_day = next(iter(decisions))
    first_execution = decisions[initial_day]
    evaluation = sessions[sessions >= first_execution]

    marks = closes.loc[initial_day:evaluation[-1], assets]
    _require_prices(marks, "評估期間的收盤價")
    fills = marks
    if config.execution != "close":
        if execution_prices is None:
            raise ValueError("open 或 custom 模式需提供 execution_prices。")
        fills = _daily_frame(execution_prices, "成交價").reindex(index=evaluation, columns=assets)

    accounts = {strategy: _Account(np.zeros(len(assets), dtype=float), config.initial_cash)
                for strategy in STRATEGIES}
    nav_rows: list[dict[str, float]] = []
    realized_rows: list[FloatArray] = []
    trade_rows: list[dict[str, object]] = []
    decision_rows: list[dict[str, object]] = []
    target_rows: dict[tuple[pd.Timestamp, str], FloatArray] = {}
    pending: dict[pd.Timestamp, list[_Order]] = {}

    with threadpool_limits(limits=1):
        # 使用與 ML 相同的歷史日報酬、無風險基準及 Ledoit–Wolf 共變異數。
        # 代理欄只用來確保取樣日相同，MVO 報酬來自可交易標的本身。
        equity = equity_proxy or next((ticker for ticker in EQUITY_PROXIES if ticker in closes), None)
        bond = bond_proxy or next((ticker for ticker in BOND_PROXIES if ticker in closes), None)
        columns = list(dict.fromkeys([*assets, *(ticker for ticker in (equity, bond) if ticker is not None)]))
        common = closes.loc[:next(reversed(decisions)), columns]
        common = common.where(np.isfinite(common) & (common > 0)).dropna()[assets]
        risk_free_index = _cash_index(common.index, risk_free_rate)
        past_excess = common.pct_change(fill_method=None).sub(risk_free_index.pct_change(fill_method=None), axis=0)

        def review(day: pd.Timestamp, mark: FloatArray) -> None:
            """保存收盤時已知的目標及門檻判斷，排程到下一個交易日。"""
            estimate = estimates[day]
            historical = past_excess.loc[:day].tail(config.model.covariance_days).mean() * TRADING_DAYS
            expected_by_strategy = {"KYC MVO": historical, "KYC ML-BL": estimate.posterior}
            for strategy in STRATEGIES:
                allocation = None
                if strategy == "Benchmark":
                    target = weights.to_numpy(dtype=float)
                else:
                    allocation = optimize_portfolio(
                        expected_by_strategy[strategy], estimate.covariance, profile,
                        asset_classes=asset_classes, single_asset_caps=single_asset_caps,
                    )
                    target = _allocation_target(allocation, day, strategy)
                target_rows[(day, strategy)] = target.copy()
                current = accounts[strategy].asset_weights(mark)
                reason, gap = _order_reason(accounts[strategy], current, target, band)
                execution_day = decisions[day]
                audit: dict[str, object] = {
                    "decision_date": day, "execution_date": execution_day, "strategy": strategy,
                    "rebalance_reason": reason, "max_target_gap": gap, "rebalance_band": band,
                    "allocation_status": allocation.status if allocation is not None else None,
                    "target_annual_volatility": allocation.annual_volatility if allocation is not None else None,
                    "volatility_limit_met": allocation.volatility_limit_met if allocation is not None else None,
                    "regime": estimate.regime if strategy == "KYC ML-BL" else None, "trade_count": 0,
                }
                decision_rows.append(audit)
                if reason is not None:
                    pending.setdefault(execution_day, []).append(
                        _Order(day, execution_day, strategy, target, reason, audit),
                    )

        review(initial_day, marks.loc[initial_day].to_numpy(dtype=float))
        for day in evaluation:
            orders = pending.pop(day, ())
            if orders:
                fill = fills.loc[day]
                _require_prices(fill, f"{day.date()} 的 {config.execution} 成交價")
                execution_values = fill.to_numpy(dtype=float)
                for order in orders:
                    rows = _execute_order(
                        accounts[order.strategy], order, execution_values, assets, config.fractional_shares,
                        config.transaction_cost_rate,
                    )
                    order.audit["trade_count"] = len(rows)
                    trade_rows.extend(rows)
            mark = marks.loc[day].to_numpy(dtype=float)
            row = {}
            for strategy, account in accounts.items():
                nav = account.market_value(mark)
                row[strategy] = nav
                realized_rows.append(np.r_[account.asset_weights(mark), account.cash / nav])
            nav_rows.append(row)
            if day in decisions:
                review(day, mark)

    nav = pd.DataFrame(nav_rows, index=evaluation.rename("timestamp"), columns=STRATEGIES)
    trades = pd.DataFrame(trade_rows, columns=TRADE_COLUMNS)
    realized = pd.DataFrame(
        realized_rows, columns=[*assets, "cash_weight"],
        index=pd.MultiIndex.from_product(
            [evaluation, STRATEGIES], names=["timestamp", "strategy"],
        ),
    )
    targets = pd.DataFrame(
        list(target_rows.values()), columns=assets,
        index=pd.MultiIndex.from_tuples(list(target_rows), names=["decision_date", "strategy"]),
    )
    audit = pd.DataFrame(decision_rows, columns=DECISION_COLUMNS)
    metrics = compute_performance_metrics(
        nav, trades, initial_cash=config.initial_cash, initial_date=initial_day, risk_free_rate=risk_free_rate,
    )
    return BacktestResult(nav, realized, targets, trades, audit, metrics, initial_day)


def _yahoo_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """下載示範用、相同調整基準的 Yahoo 收盤、開盤與成交量。"""
    end = pd.Timestamp(date.today())
    start = end.to_period("Q").start_time - pd.DateOffset(
        years=DEFAULT_BACKTEST_YEARS + DEFAULT_HISTORY_YEARS - 1, months=1,
    )
    cutoff = end - pd.Timedelta(days=1)
    snapshot = download_market_snapshot(
        DEFAULT_ASSETS, start, cutoff, require_open=True,
        warmup_before=cutoff - pd.DateOffset(years=DEFAULT_HISTORY_YEARS),
    )
    return snapshot.close, snapshot.open, snapshot.volume


def _offline_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """建立離線可重現的十年合成行情與開盤跳空。"""
    rng = np.random.default_rng(SEED)
    sessions = pd.bdate_range("2015-11-02", "2026-01-09")
    tickers = (*DEFAULT_ASSETS, "IWM", "BIL")
    assumptions = {
        "SPY": (1.0, 0.004), "QQQ": (1.2, 0.006), "TLT": (-0.23, 0.005),
        "IEF": (-0.15, 0.003), "GLD": (0.07, 0.008), "VNQ": (0.85, 0.006),
        "SGOV": (0.0, 0.00012), "IWM": (1.1, 0.006), "BIL": (0.0, 0.00012),
    }
    exposure, residual_vol = np.array([assumptions[ticker] for ticker in tickers]).T
    volatility = np.resize(np.repeat([0.006, 0.02, 0.009, 0.015], 150), len(sessions))
    factor = rng.normal(size=len(sessions)) * volatility
    shape = (len(sessions), len(tickers))
    growth = 0.00017 + factor[:, None] * exposure + rng.normal(size=shape) * residual_vol
    closes = pd.DataFrame(100 * np.exp(np.cumsum(growth, axis=0)), index=sessions, columns=tickers)
    opens = closes.shift(1, fill_value=100) * np.exp(rng.normal(0, 0.002, shape))
    volume = pd.DataFrame(rng.lognormal(14, 0.4, shape), index=sessions, columns=tickers)
    return closes, opens, volume


def main(argv: Sequence[str] | None = None) -> int:
    """執行預設五年回測並印出三策略績效與前十筆交易。"""
    parser = argparse.ArgumentParser(description="五年市場基準、KYC MVO 與 ML-BL 回測")
    parser.add_argument("--offline", action="store_true", help="使用合成行情，無須連線。")
    parser.add_argument("--quarterly", action="store_true", help="採季頻並使用較短的訓練與校準期間。")
    parser.add_argument("--open", action="store_true", help="改用下一交易日開盤成交。")
    parser.add_argument("--whole-shares", action="store_true", help="向下取整到股票單位。")
    parser.add_argument("--no-xgboost", action="store_true", help="強制以 sklearn 取代 XGBoost。")
    parser.add_argument("--integration", choices=("regime", "equal", "market", "fundamental"),
                        default=DEFAULT_INTEGRATION_MODE)
    args = parser.parse_args(argv)
    closes, opens, volume = _offline_data() if args.offline else _yahoo_data()
    model = EngineConfig(integration_mode=args.integration, prefer_xgboost=not args.no_xgboost)
    if args.quarterly:
        model = replace(model, frequency="Q", training_periods=10, calibration_periods=6)
    config = BacktestConfig(
        model=model, execution="open" if args.open else "close", fractional_shares=not args.whole_shares,
    )
    profile = {
        "risk_aversion_A": 5.5, "traffic_light": "yellow",
        "constraints": {**KYC_RISK_LIMITS["Yellow"]._asdict(), "max_volatility": KYC_VOLATILITY_CAPS["Moderate"]},
    }
    result = run_backtest(
        closes, profile, volume=volume, execution_prices=opens, universe=DEFAULT_ASSETS, config=config,
    )
    if args.offline:
        trades = result.trades
        index = closes.index
        if trades.empty or not (trades["timestamp"] == index[index.get_indexer(trades["decision_date"]) + 1]).all():
            raise AssertionError("成交應落在決策後的下一個交易日。")
        np.testing.assert_allclose(trades["transaction_cost"], trades["trade_value"] * TRANSACTION_COST_RATE)
        np.testing.assert_allclose(result.realized_weights.sum(axis=1), 1.0)
    print(f"{result.nav.index[0].date()} 至 {result.nav.index[-1].date()}  {model.integration_mode}")
    print("\n三策略績效（比率以小數表示）")
    print(result.metrics.to_string(float_format=lambda value: f"{value:,.4f}"))
    print("\n前十筆交易")
    print(result.trades.head(10).to_string(index=False, float_format=lambda value: f"{value:,.6f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

