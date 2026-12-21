"""Long-only rebalancing for a persistent local account or Alpaca Paper Trading.

Install pandas and, for Alpaca, requests. Run this file for an offline demo.
Local fills use the prices approved with the basket. Alpaca reports actual
broker status and fill data.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_UP
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from typing import Literal, Protocol, TypeAlias, TypedDict
from uuid import uuid4

import pandas as pd

from config import (
    DEFAULT_MIN_ORDER_VALUE_USD, DEFENSIVE_ASSET_CLASSES, RISKY_ASSET_CLASSES, TRADING_DAYS,
    asset_class, default_asset_cap,
)

Mode: TypeAlias = Literal["local", "alpaca"]
Side: TypeAlias = Literal["SELL", "BUY"]
Number: TypeAlias = float | int | Decimal
PriceMap: TypeAlias = Mapping[str, Number] | pd.Series
PAPER_URL = "https://paper-api.alpaca.markets/v2"
FRACTION = Decimal("0.000000001")
ZERO = Decimal(0)
ONE = Decimal(1)
WEIGHT_TOLERANCE = Decimal("0.00000001")
ORDER_COLUMNS = ("ticker", "action", "qty", "reference_price", "estimated_trade_value", "estimated_commission")
FILL_COLUMNS = (
    "order_id", "client_order_id", "basket_id", "ticker", "action", "requested_qty",
    "status", "filled_price", "filled_qty", "commission", "timestamp", "message",
)


class _PositionRecord(TypedDict):
    qty: str
    average_cost: str


class _AccountRecord(TypedDict):
    cash: str
    positions: dict[str, _PositionRecord]
    last_updated: str
    account_id: str
    revision: str


class ExecutionError(RuntimeError):
    """The account or broker could not complete an execution operation."""


class _BrokerError(ExecutionError):
    """An Alpaca failure with an optional HTTP status code."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decimal(value: object, label: str) -> Decimal:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{label} 必須是數值。") from error
    if not number.is_finite():
        raise ValueError(f"{label} 必須是有限數值。")
    return number


def _rounded_down(value: Decimal, increment: Decimal) -> Decimal:
    return value.quantize(increment, rounding=ROUND_DOWN)


def _atomic_write(path: Path, content: str) -> None:
    """Publish a complete UTF-8 file without exposing a partially written version."""
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Position:
    """Long position and average acquisition cost per share."""

    qty: Decimal
    average_cost: Decimal


@dataclass(frozen=True)
class AccountState:
    """Cash, positions and UTC snapshot time. Monetary values use Decimal."""

    cash: Decimal
    positions: dict[str, Position]
    last_updated: str
    account_id: str
    revision: str

    def to_record(self) -> _AccountRecord:
        """Serialize decimal values as strings to preserve precision across restarts."""
        return {
            "cash": str(self.cash),
            "positions": {
                ticker: {"qty": str(position.qty), "average_cost": str(position.average_cost)}
                for ticker, position in self.positions.items()
            },
            "last_updated": self.last_updated,
            "account_id": self.account_id,
            "revision": self.revision,
        }

    @classmethod
    def from_record(cls, record: _AccountRecord) -> AccountState:
        """Read the persistent account snapshot."""
        return cls(
            _decimal(record["cash"], "現金"),
            {ticker: Position(_decimal(data["qty"], "股數"), _decimal(data["average_cost"], "平均成本"))
             for ticker, data in record["positions"].items()},
            str(record["last_updated"]), str(record["account_id"]), str(record["revision"]),
        )


@dataclass(frozen=True)
class _Order:
    ticker: str
    side: Side
    qty: Decimal
    price: Decimal


@dataclass(frozen=True)
class OrderBasket:
    """Immutable plan. DataFrame properties return fresh previews on each access."""

    needs_rebalance: bool
    reason: str
    estimated_commission: float
    basket_id: str
    mode: Mode
    account_id: str
    account_revision: str
    commission_rate: Decimal
    _orders: tuple[_Order, ...] = field(repr=False)
    _weights: tuple[tuple[str, Decimal, Decimal, Decimal], ...] = field(repr=False)
    _decisions: tuple[tuple[str, str], ...] = field(repr=False, default=())

    @property
    def orders_df(self) -> pd.DataFrame:
        """Planned sell and buy instructions in execution order."""
        rows = []
        for order in self._orders:
            value = order.qty * order.price
            rows.append((order.ticker, order.side, float(order.qty), float(order.price),
                         float(value), float(value * self.commission_rate)))
        return pd.DataFrame(rows, columns=ORDER_COLUMNS)

    @property
    def weights_comparison_df(self) -> pd.DataFrame:
        """Before, target and projected after weights, including idle cash."""
        rows = [(ticker, float(before), float(target), float(after))
                for ticker, before, target, after in self._weights]
        return pd.DataFrame(rows, columns=("ticker", "weight_before", "target_weight", "weight_after"))

    @property
    def review_df(self) -> pd.DataFrame:
        """Show every asset, including the reason for skipped adjustments."""
        reasons = dict(self._decisions)
        frame = self.weights_comparison_df
        frame["reason"] = frame["ticker"].map(reasons).fillna("現金保留目標")
        return frame


@dataclass(frozen=True)
class ProjectedRisk:
    risky_weight: float
    defensive_weight: float
    annual_volatility: float
    violations: tuple[str, ...]


class RiskConstraints(Protocol):
    max_risky_weight: float
    min_defensive_weight: float
    max_annual_volatility: float


def assess_projected_risk(basket: OrderBasket, constraints: RiskConstraints, prices: pd.DataFrame) -> ProjectedRisk:
    """Check projected weights and estimate volatility from the latest common daily returns."""
    weights = {ticker: float(after) for ticker, _, _, after in basket._weights}
    if (not weights or any(not math.isfinite(value) or value < 0 for value in weights.values())
            or abs(sum(weights.values()) - 1.0) > 1e-8):
        raise ValueError("預估調整後權重無效，無法檢查風險。")
    limits = (constraints.max_risky_weight, constraints.min_defensive_weight, constraints.max_annual_volatility)
    if any(not math.isfinite(float(value)) or not 0 <= value <= 1 for value in limits):
        raise ValueError("風險限制無效，無法檢查委託。")
    holdings = {ticker: weight for ticker, weight in weights.items() if ticker != "現金" and weight > 1e-12}
    risky = sum(weight for ticker, weight in holdings.items() if asset_class(ticker) in RISKY_ASSET_CLASSES)
    defensive = weights.get("現金", 0.0) + sum(
        weight for ticker, weight in holdings.items() if asset_class(ticker) in DEFENSIVE_ASSET_CLASSES
    )
    violations = []
    tolerance = 1e-8
    if risky > constraints.max_risky_weight + tolerance:
        violations.append(f"高風險資產 {risky:.2%} 超過上限 {constraints.max_risky_weight:.2%}。")
    if defensive < constraints.min_defensive_weight - tolerance:
        violations.append(f"防禦資產與現金 {defensive:.2%} 低於下限 {constraints.min_defensive_weight:.2%}。")
    for ticker, weight in holdings.items():
        cap = default_asset_cap(ticker, asset_class(ticker))
        if weight > cap + tolerance:
            violations.append(f"{ticker} 預估權重 {weight:.2%} 超過單一標的上限 {cap:.2%}。")
    if holdings:
        if not set(holdings).issubset(prices.columns):
            raise ValueError("缺少持倉標的的歷史行情，無法檢查調整後波動。")
        history = prices.loc[:, list(holdings)].tail(TRADING_DAYS + 1)
        if len(history) < 61 or history.isna().any().any() or (history <= 0).any().any():
            raise ValueError("共同歷史行情不足或無效，無法檢查調整後波動。")
        returns = history.pct_change(fill_method=None).dropna()
        if len(returns) < 60 or not all(math.isfinite(float(value)) for value in returns.to_numpy().flat):
            raise ValueError("共同歷史行情不足或無效，無法檢查調整後波動。")
        covariance = returns.cov() * TRADING_DAYS
        vector = pd.Series(holdings)
        covariance = covariance.reindex(index=vector.index, columns=vector.index)
        variance = float(vector @ covariance @ vector)
        if not math.isfinite(variance) or variance < -1e-12:
            raise ValueError("無法計算調整後波動。")
        volatility = math.sqrt(max(variance, 0.0))
    else:
        volatility = 0.0
    if volatility > constraints.max_annual_volatility + tolerance:
        violations.append(f"預估年化波動 {volatility:.2%} 超過上限 {constraints.max_annual_volatility:.2%}。")
    return ProjectedRisk(risky, defensive, volatility, tuple(violations))


class RoboExecutionAgent:
    """Manage account snapshots, plan rebalances, and execute approved baskets.

    Local snapshots and CSV history live in data_dir. A journal allows recovery
    if the process stops between publication of the JSON account and CSV.
    Alpaca credentials may come from constructor arguments or the standard
    APCA_API_KEY_ID / APCA_API_SECRET_KEY environment variables.
    """

    def __init__(
        self, mode: Mode = "local", *, data_dir: str | Path = ".",
        api_key: str | None = None, api_secret: str | None = None,
        request_timeout: float = 10.0, fill_timeout: float = 12.0, poll_interval: float = 0.5,
    ) -> None:
        if mode not in ("local", "alpaca"):
            raise ValueError("mode 須為 local 或 alpaca。")
        if (not all(0 < v < float("inf") for v in (request_timeout, poll_interval))
                or not 0 <= fill_timeout < float("inf")):
            raise ValueError("請提供有效的請求逾時、成交等待和輪詢間隔。")
        self.mode = mode
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.state_path = self.data_dir / "account_state.json"
        self.history_path = self.data_dir / "live_trade_history.csv"
        self._journal_path = self.data_dir / ".execution_pending.json"
        self._lock_path = self.data_dir / f".execution_{mode}_lock.sqlite3"
        self._api_key = (os.getenv("APCA_API_KEY_ID", "") if api_key is None else api_key).strip()
        self._api_secret = (os.getenv("APCA_API_SECRET_KEY", "") if api_secret is None else api_secret).strip()
        self._request_timeout = request_timeout
        self._fill_timeout = fill_timeout
        self._poll_interval = poll_interval

    @contextmanager
    def _execution_lock(self) -> Iterator[None]:
        """Serialize account writers using this data directory."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._lock_path, timeout=10)
        try:
            connection.execute("BEGIN EXCLUSIVE")
            if self.mode == "local":
                self._recover_local_commit()
            yield
        finally:
            connection.close()

    def _recover_local_commit(self) -> None:
        if not self._journal_path.exists():
            return
        transaction = json.loads(self._journal_path.read_text(encoding="utf-8"))
        pending = transaction["fills"]
        history: list[dict[str, str]] = []
        if self.history_path.exists():
            with self.history_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if tuple(reader.fieldnames or ()) != FILL_COLUMNS:
                    raise ExecutionError("現有交易帳本欄位與執行器版本不符。")
                history = list(reader)
        existing = {row["order_id"] for row in history}
        remaining = [row for row in pending if row["order_id"] not in existing]
        if remaining:
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=FILL_COLUMNS)
            writer.writeheader()
            writer.writerows(history)
            writer.writerows(remaining)
            _atomic_write(self.history_path, output.getvalue())
        self._save_local(AccountState.from_record(transaction["state"]))
        self._journal_path.unlink()

    def _load_local(self) -> AccountState:
        if self.state_path.exists():
            return AccountState.from_record(json.loads(self.state_path.read_text(encoding="utf-8")))
        state = AccountState(ZERO, {}, _utc_now(), uuid4().hex, uuid4().hex)
        self._save_local(state)
        return state

    def _save_local(self, state: AccountState) -> None:
        _atomic_write(self.state_path, json.dumps(state.to_record(), ensure_ascii=False, indent=2))

    def reset_account(self, initial_cash: Number) -> AccountState:
        """Create a new local cash account and retain the trade history."""
        if self.mode != "local":
            raise ExecutionError("重置資金僅適用於本機帳戶。")
        cash = _decimal(initial_cash, "初始本金")
        if cash < 0:
            raise ValueError("初始本金至少為 0。")
        with self._execution_lock():
            state = AccountState(cash, {}, _utc_now(), uuid4().hex, uuid4().hex)
            self._save_local(state)
            return state

    def deposit_cash(self, amount: Number) -> AccountState:
        """Add positive cash to the local account, invalidating older baskets."""
        if self.mode != "local":
            raise ExecutionError("入金僅適用於本機帳戶。")
        deposit = _decimal(amount, "入金")
        if deposit <= 0:
            raise ValueError("入金必須大於 0。")
        with self._execution_lock():
            state = self._load_local()
            state = AccountState(
                state.cash + deposit, state.positions, _utc_now(), state.account_id, uuid4().hex,
            )
            self._save_local(state)
            return state

    def delete_local_data(self) -> tuple[str, ...]:
        """Delete the local account and transaction ledger, serialized with writers."""
        if self.mode != "local":
            raise ExecutionError("僅能刪除本機模擬帳戶資料。")
        removed = []
        try:
            with self._execution_lock():
                for path in (self.state_path, self.history_path):
                    if path.is_file():
                        path.unlink()
                        removed.append(path.name)
        except sqlite3.Error as error:
            raise ExecutionError("無法鎖定本機帳戶資料。") from error
        return tuple(removed)


    def _request(
        self, method: Literal["GET", "POST"], path: str, *,
        payload: dict[str, str] | None = None, params: dict[str, str] | None = None,
    ) -> object:
        if not self._api_key or not self._api_secret:
            raise _BrokerError("請設定 Alpaca Paper API Key 和 Secret。")
        try:
            import requests
        except ImportError as error:
            raise _BrokerError("Alpaca 後端需要 requests，請執行 pip install requests。") from error
        try:
            response = requests.request(
                method, PAPER_URL + path, json=payload, params=params,
                headers={"APCA-API-KEY-ID": self._api_key, "APCA-API-SECRET-KEY": self._api_secret},
                timeout=self._request_timeout, allow_redirects=False,
            )
        except requests.RequestException as error:
            raise _BrokerError("Alpaca Paper 連線中斷或逾時。") from error
        if not 200 <= response.status_code < 300:
            detail = "；請確認是 Paper Trading 帳號的金鑰" if response.status_code in (401, 403) else ""
            raise _BrokerError(f"Alpaca Paper 回應 HTTP {response.status_code}{detail}。", response.status_code)
        try:
            return response.json()
        except ValueError as error:
            raise _BrokerError("Alpaca Paper 回傳無法解析的 JSON。") from error

    @staticmethod
    def _object(data: object) -> dict[str, object]:
        if not isinstance(data, dict):
            raise _BrokerError("Alpaca Paper 回傳的物件格式不符。")
        return data

    def _broker_account(self) -> AccountState:
        account = self._object(self._request("GET", "/account"))
        records = self._request("GET", "/positions")
        if not isinstance(records, list):
            raise _BrokerError("Alpaca Paper 回傳的持倉格式不符。")
        try:
            cash = _decimal(account["cash"], "Alpaca 現金")
            account_id = str(account["id"])
            positions: dict[str, Position] = {}
            for raw in records:
                item = self._object(raw)
                ticker = str(item["symbol"])
                qty = _decimal(item["qty"], f"{ticker} 股數")
                if item.get("side") == "short" or qty < 0:
                    raise ExecutionError("目前帳戶有空頭持倉，請使用純多頭帳戶。")
                if qty > 0:
                    cost = _decimal(item["avg_entry_price"], f"{ticker} 平均成本")
                    positions[ticker] = Position(qty, cost)
        except (ValueError, KeyError) as error:
            raise _BrokerError("Alpaca Paper 現金或持倉資料缺少有效欄位。") from error
        if cash < ZERO:
            raise ExecutionError("Alpaca 帳戶現金為負，無法產生純現金調倉。")
        revision = json.dumps([str(cash.normalize()), sorted((ticker, str(p.qty.normalize()))
                                                               for ticker, p in positions.items())])
        return AccountState(cash, positions, _utc_now(), account_id, revision)

    def get_account_state(self) -> AccountState:
        """Return current local or broker cash and position quantities."""
        if self.mode == "alpaca":
            return self._broker_account()
        with self._execution_lock():
            return self._load_local()

    def generate_rebalance_orders(
        self, target_weights: PriceMap, current_prices: PriceMap, rebalance_band: Number = 0.03,
        commission_bps: Number = 15.0, allow_fractional: bool = True,
        minimum_order_value: Number = DEFAULT_MIN_ORDER_VALUE_USD,
    ) -> OrderBasket:
        """Plan a cash-only basket without placing trades.

        Weights are fractions summing to at most one, leaving any remainder as
        cash. Unspecified holdings target zero, so provide prices for the union
        of current positions and target symbols. The band is an absolute
        percentage-point difference for each asset. The minimum is in USD.
        """
        band = _decimal(rebalance_band, "容忍偏離帶")
        fee_rate = _decimal(commission_bps, "手續費 bps") / 10_000
        minimum = _decimal(minimum_order_value, "最小下單金額")
        if not ZERO <= band <= ONE or not ZERO <= fee_rate < ONE or minimum < ZERO:
            raise ValueError("容忍帶須介於 0 與 1，手續費須介於 0（含）與 10,000（不含）bps，最小下單金額不可為負。")
        target = _ticker_values(target_weights, "目標權重")
        quotes = _ticker_values(current_prices, "參考價格")
        total = sum(target.values(), ZERO)
        if not target or any(v < ZERO for v in target.values()) or total > ONE + WEIGHT_TOLERANCE:
            raise ValueError("請提供非負目標權重，且加總不得超過 100%。")
        if abs(total - ONE) <= WEIGHT_TOLERANCE:
            target = {ticker: weight / total for ticker, weight in target.items()}
        cash_target = ONE - sum(target.values(), ZERO)

        state = self.get_account_state()
        symbols = sorted(state.positions.keys() | target.keys())
        missing = [ticker for ticker in symbols if quotes.get(ticker, ZERO) <= ZERO]
        if missing:
            raise ValueError("以下標的需有正數市價：" + "、".join(missing))
        held = {ticker: state.positions.get(ticker, Position(ZERO, ZERO)).qty for ticker in symbols}
        values = {ticker: held[ticker] * quotes[ticker] for ticker in symbols}
        nav = state.cash + sum(values.values(), ZERO)
        if nav <= ZERO:
            raise ExecutionError("帳戶淨值需大於 0，請先入金或重置本金。")
        before = {ticker: values[ticker] / nav for ticker in symbols}
        cash_before = state.cash / nav
        target = {ticker: target.get(ticker, ZERO) for ticker in symbols}
        orders, cash, quantities, commission, decisions = self._size_orders(
            state, held, quotes, target, nav, fee_rate, FRACTION if allow_fractional else ONE,
            band, minimum, cash_target,
        )
        post_values = {ticker: quantities[ticker] * quotes[ticker] for ticker in symbols}
        post_nav = cash + sum(post_values.values(), ZERO)
        if post_nav <= ZERO:
            raise ExecutionError("預估交易費用後帳戶淨值不足。")
        after = {ticker: post_values[ticker] / post_nav for ticker in symbols}
        cash_after = cash / post_nav
        reason = "已依偏離帶、最小金額及現金優先產生委託。" if orders else "目前沒有符合條件的委託；請查看各標的原因。"
        comparisons = tuple((ticker, before[ticker], target[ticker], after[ticker]) for ticker in symbols)
        comparisons += (("現金", cash_before, cash_target, cash_after),)
        return OrderBasket(
            bool(orders), reason, float(commission), uuid4().hex, self.mode,
            state.account_id, state.revision, fee_rate, orders, comparisons, tuple(decisions.items()),
        )

    def _size_orders(
        self, state: AccountState, held: dict[str, Decimal], quotes: dict[str, Decimal],
        targets: dict[str, Decimal], nav: Decimal, fee: Decimal, increment: Decimal,
        band: Decimal, minimum: Decimal, cash_target: Decimal,
    ) -> tuple[tuple[_Order, ...], Decimal, dict[str, Decimal], Decimal, dict[str, str]]:
        # Asset eligibility is determined from the same initial account snapshot.
        # Reserve target cash, then use existing cash before selling only what is
        # needed to fund eligible buys or restore the target cash balance.
        decisions: dict[str, str] = {}
        buys: list[tuple[str, Decimal, Decimal]] = []
        sells: list[tuple[str, Decimal, Decimal]] = []
        for ticker in held:
            gap = nav * targets[ticker] - held[ticker] * quotes[ticker]
            if abs(gap / nav) <= band + Decimal("1e-15"):
                decisions[ticker] = "毋須調整（偏離未超過再平衡帶）"
                continue
            side: Side = "BUY" if gap > ZERO else "SELL"
            price = quotes[ticker]
            if self.mode == "alpaca":
                tick = Decimal("0.01") if price >= ONE else Decimal("0.0001")
                price = price.quantize(tick, rounding=ROUND_UP if side == "SELL" else ROUND_DOWN)
                if price <= ZERO:
                    raise ValueError(f"{ticker} 的報價低於 Alpaca 支援的委託價格。")
            qty = _rounded_down(abs(gap) / quotes[ticker], increment)
            if side == "SELL":
                qty = min(qty, held[ticker])
            if qty <= ZERO or qty * price < minimum:
                decisions[ticker] = f"毋須下單（未達最小金額 USD {minimum} 或可交易股數）"
            elif side == "BUY":
                buys.append((ticker, qty, price))
            else:
                sells.append((ticker, qty, price))

        buys.sort(key=lambda item: (-(item[1] * item[2]), item[0]))
        sells.sort(key=lambda item: (-(item[1] * item[2]), item[0]))
        cash = state.cash
        quantities = held.copy()
        orders: list[_Order] = []
        commission = ZERO
        reserve = nav * cash_target
        buy_cost = sum((qty * price * (ONE + fee) for _, qty, price in buys), ZERO)
        deficit = max(ZERO, reserve + buy_cost - cash)
        for ticker, maximum_qty, price in sells:
            if deficit <= ZERO:
                decisions[ticker] = "無須賣出籌措資金，暫緩賣出；可能仍超過目標權重"
                continue
            requested = max(deficit / (price * (ONE - fee)), minimum / price)
            qty = min(maximum_qty, requested.quantize(increment, rounding=ROUND_UP))
            if qty <= ZERO or qty * price < minimum:
                decisions[ticker] = f"毋須下單（未達最小金額 USD {minimum}）"
                continue
            value = qty * price
            cost = value * fee
            cash += value - cost
            quantities[ticker] -= qty
            commission += cost
            deficit = max(ZERO, deficit - (value - cost))
            orders.append(_Order(ticker, "SELL", qty, price))
            decisions[ticker] = "賣出以補足買入或目標現金所需資金"

        for ticker, maximum_qty, price in buys:
            available = max(ZERO, cash - reserve)
            qty = min(maximum_qty, _rounded_down(available / (price * (ONE + fee)), increment))
            if qty <= ZERO:
                decisions[ticker] = "毋須下單（可用資金不足）"
                continue
            value = qty * price
            if value < minimum:
                decisions[ticker] = f"毋須下單（可用資金下的金額低於 USD {minimum}）"
                continue
            cost = value * fee
            cash -= value + cost
            quantities[ticker] += qty
            commission += cost
            orders.append(_Order(ticker, "BUY", qty, price))
            decisions[ticker] = "優先使用現金買入" if qty == maximum_qty else "資金有限，部分買入"
        return tuple(orders), cash, quantities, commission, decisions

    @staticmethod
    def _check_basket(basket: OrderBasket, state: AccountState, *, check_revision: bool = True) -> None:
        if basket.account_id != state.account_id:
            raise ExecutionError("核准的訂單籃所屬帳戶已變更。")
        if check_revision and basket.account_revision != state.revision:
            raise ExecutionError("帳戶現金或持倉已變動，請重新產生及核准訂單籃。")

    def execute_orders(self, basket: OrderBasket) -> pd.DataFrame:
        """Execute an already user-approved basket and return one row per instruction.

        Call only after the user has reviewed and approved orders_df. Local
        fills commit together. Alpaca uses day limit orders, polls broker status
        and halts later instructions if a prior order is not entirely filled.
        """
        if basket.mode != self.mode:
            raise ExecutionError("訂單籃的執行後端與帳戶模式不符。")
        if not basket.needs_rebalance:
            return pd.DataFrame(columns=FILL_COLUMNS)
        if self.mode == "alpaca":
            with self._execution_lock():
                rows = self._execute_alpaca(basket)
        else:
            rows = self._execute_local(basket)
        return pd.DataFrame(rows, columns=FILL_COLUMNS).astype(
            {"requested_qty": float, "filled_price": float, "filled_qty": float, "commission": float},
        )

    def _execute_local(self, basket: OrderBasket) -> list[dict[str, object]]:
        with self._execution_lock():
            state = self._load_local()
            self._check_basket(basket, state)
            cash = state.cash
            positions = state.positions.copy()
            timestamp = _utc_now()
            rows = []
            for index, order in enumerate(basket._orders):
                position = positions.get(order.ticker, Position(ZERO, ZERO))
                value = order.qty * order.price
                fee = value * basket.commission_rate
                if order.side == "SELL":
                    remaining = position.qty - order.qty
                    if remaining < ZERO:
                        raise ExecutionError(f"{order.ticker} 賣出股數超過持倉。")
                    if remaining == ZERO:
                        positions.pop(order.ticker)
                    else:
                        positions[order.ticker] = Position(remaining, position.average_cost)
                    cash += value - fee
                else:
                    cash -= value + fee
                    if cash < ZERO:
                        raise ExecutionError("可用現金不足以支付買單和費用。")
                    qty = position.qty + order.qty
                    average = (position.qty * position.average_cost + value + fee) / qty
                    positions[order.ticker] = Position(qty, average)
                client_id = _client_id(basket, index)
                rows.append(_fill_row(basket, order, client_id, "FILLED", order_id=client_id,
                                      price=order.price, qty=order.qty, commission=fee, timestamp=timestamp))
            updated = AccountState(cash, positions, timestamp, state.account_id, uuid4().hex)
            _atomic_write(self._journal_path, json.dumps({"state": updated.to_record(), "fills": rows}))
            self._recover_local_commit()
            return rows



    def _find_order(self, client_id: str) -> dict[str, object] | None:
        try:
            return self._object(self._request("GET", "/orders:by_client_order_id",
                                              params={"client_order_id": client_id}))
        except _BrokerError as error:
            if error.status_code == 404:
                return None
            raise

    def _wait_for_order(self, order: dict[str, object]) -> dict[str, object]:
        deadline = time.monotonic() + self._fill_timeout
        final = {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}
        while str(order.get("status")) not in final and order.get("id"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(self._poll_interval, remaining))
            try:
                order = self._object(self._request("GET", f"/orders/{order['id']}"))
            except _BrokerError:
                break
        return order

    def _submit_order(self, order: _Order, client_id: str) -> dict[str, object]:
        payload = {
            "client_order_id": client_id, "symbol": order.ticker, "side": order.side.lower(),
            "type": "limit", "time_in_force": "day",
            "qty": format(order.qty, "f"), "limit_price": format(order.price, "f"),
        }
        try:
            return self._object(self._request("POST", "/orders", payload=payload))
        except _BrokerError as error:
            # Reconcile ambiguous responses before exposing a retry to the caller.
            try:
                existing = self._find_order(client_id)
            except _BrokerError:
                return {"status": "unknown", "message": str(error)}
            if existing is not None:
                return existing
            status = "rejected" if error.status_code in (400, 401, 403, 422) else "unknown"
            return {"status": status, "message": str(error)}

    def _execute_alpaca(self, basket: OrderBasket) -> list[dict[str, object]]:
        state = self.get_account_state()
        self._check_basket(basket, state, check_revision=False)
        rows: list[dict[str, object]] = []
        ids = [_client_id(basket, index) for index in range(len(basket._orders))]
        existing = [self._find_order(client_id) for client_id in ids]
        # Once the broker knows any order, a replay is status reconciliation only.
        if any(item is not None for item in existing):
            for order, client_id, record in zip(basket._orders, ids, existing):
                if record is not None:
                    rows.append(_broker_fill(basket, order, client_id, self._wait_for_order(record)))
                else:
                    rows.append(_fill_row(basket, order, client_id, "NOT_SUBMITTED",
                                          message="舊訂單籃僅查詢狀態，剩餘部位請重新規劃。"))
            return rows
        self._check_basket(basket, state)
        pending = self._request("GET", "/orders", params={"status": "open", "limit": "1"})
        if not isinstance(pending, list):
            raise _BrokerError("Alpaca Paper 回傳的未結委託格式不符。")
        if pending:
            raise ExecutionError("帳戶仍有未結委託，請先核對成交或撤單後重新規劃。")
        state = self.get_account_state()
        self._check_basket(basket, state)
        cash = state.cash
        can_continue = True
        for order, client_id in zip(basket._orders, ids):
            if not can_continue:
                rows.append(_fill_row(basket, order, client_id, "NOT_SUBMITTED",
                                      message="前筆委託未確認完整成交，後續委託已停止。"))
                continue
            if order.side == "BUY":
                try:
                    available = min(cash, self.get_account_state().cash)
                except ExecutionError as error:
                    rows.append(_fill_row(basket, order, client_id, "NOT_SUBMITTED", message=str(error)))
                    can_continue = False
                    continue
                if available < order.qty * order.price * (ONE + basket.commission_rate):
                    rows.append(_fill_row(basket, order, client_id, "NOT_SUBMITTED",
                                          message="券商現金尚不足以支付買單與預留費用。"))
                    can_continue = False
                    continue
            record = self._wait_for_order(self._submit_order(order, client_id))
            row = _broker_fill(basket, order, client_id, record)
            rows.append(row)
            can_continue = row["status"] == "FILLED"
            if can_continue:
                value = _decimal(record["filled_qty"], "成交股數") * _decimal(record["filled_avg_price"], "成交均價")
                fee = value * basket.commission_rate
                cash += value - fee if order.side == "SELL" else -(value + fee)
        return rows


def _ticker_values(values: PriceMap, label: str) -> dict[str, Decimal]:
    result: dict[str, Decimal] = {}
    for ticker, value in values.items():
        if not isinstance(ticker, str):
            raise ValueError("標的代號須為字串。")
        symbol = ticker.strip().upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-=^]{0,31}", symbol) or symbol in result:
            raise ValueError(f"{label}包含無效或重複的標的代號。")
        result[symbol] = _decimal(value, f"{symbol} {label}")
    return result


def _client_id(basket: OrderBasket, index: int) -> str:
    return f"ra-{basket.basket_id}-{index}"


def _fill_row(
    basket: OrderBasket, order: _Order, client_id: str, status: str, *,
    order_id: str | None = None, price: Decimal | None = None, qty: Decimal = ZERO,
    commission: Decimal | None = None, timestamp: str | None = None, message: str = "",
) -> dict[str, object]:
    return {
        "order_id": order_id, "client_order_id": client_id, "basket_id": basket.basket_id,
        "ticker": order.ticker, "action": order.side, "requested_qty": str(order.qty),
        "status": status, "filled_price": str(price) if price is not None else None,
        "filled_qty": str(qty), "commission": str(commission) if commission is not None else None,
        "timestamp": timestamp or _utc_now(), "message": message,
    }


def _broker_fill(
    basket: OrderBasket, order: _Order, client_id: str, record: dict[str, object],
) -> dict[str, object]:
    status = str(record.get("status") or "unknown").upper()
    message = str(record.get("message") or "")
    order_id = str(record["id"]) if record.get("id") else None
    stamp = record.get("filled_at") or record.get("updated_at") or record.get("submitted_at")
    try:
        qty = _decimal(record.get("filled_qty") or 0, "成交股數")
        raw_price = record.get("filled_avg_price")
        price = _decimal(raw_price, "成交均價") if raw_price is not None else None
        raw_commission = record.get("commission")
        commission = _decimal(raw_commission, "券商手續費") if raw_commission is not None else None
        if (qty < ZERO or qty > order.qty or (qty > ZERO and (price is None or price <= ZERO))
                or (status == "FILLED" and (qty != order.qty or order_id is None))):
            raise ValueError("Alpaca 成交欄位與委託不一致。")
    except ValueError as error:
        status, message = "UNKNOWN", str(error)
        qty, price, commission = ZERO, None, None
    return _fill_row(
        basket, order, client_id, status, order_id=order_id, price=price, qty=qty,
        commission=commission, timestamp=str(stamp) if stamp else None, message=message,
    )


def main() -> int:
    """Run a temporary local million-unit build, price shock and rebalance."""
    with TemporaryDirectory(prefix="robo_execution_") as directory:
        agent = RoboExecutionAgent(data_dir=directory)
        agent.reset_account(1_000_000)
        targets = {"SPY": 0.60, "IEF": 0.40}
        first = agent.generate_rebalance_orders(targets, {"SPY": 480, "IEF": 95})
        print(f"期初：{first.reason}")
        print(agent.execute_orders(first).to_string(index=False))
        # Reopen using a new instance to exercise on-disk state.
        agent = RoboExecutionAgent(data_dir=directory)
        changed = agent.generate_rebalance_orders(targets, {"SPY": 600, "IEF": 92})
        assert changed.orders_df["action"].tolist() == ["SELL", "BUY"]
        print(f"\n行情變動：{changed.reason}")
        print(changed.weights_comparison_df.round(5).to_string(index=False))
        print(agent.execute_orders(changed).to_string(index=False))
        state = agent.get_account_state()
        assert state.cash >= ZERO
        assert len(pd.read_csv(agent.history_path)) == 4
        assert not agent.generate_rebalance_orders(targets, {"SPY": 600, "IEF": 92}).needs_rebalance
        print(f"\n完成：現金餘額 {state.cash:,.6f}，帳本 4 筆。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

