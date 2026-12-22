"""Shared asset, model and risk defaults for recommendations and research."""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import timedelta
from enum import Enum
from math import fsum
import re
from typing import NamedTuple


class AssetClass(str, Enum):
    EQUITY = "equity"
    REIT = "reit"
    BOND = "bond"
    CASH = "cash"
    GOLD = "gold"


DEFAULT_ASSETS = ("SPY", "QQQ", "TLT", "IEF", "GLD", "VNQ", "SGOV")
AUDIT_CLIENT_PROFILE_OPTION = "問卷使用者投資畫像"
CASH_ETFS = frozenset({"SGOV", "BIL", "SHV", "BILS", "USFR", "TFLO"})
DEFAULT_ASSET_CLASSES = {
    "SPY": AssetClass.EQUITY, "QQQ": AssetClass.EQUITY, "IWM": AssetClass.EQUITY,
    "TLT": AssetClass.BOND, "IEF": AssetClass.BOND, "GLD": AssetClass.GOLD,
    "VNQ": AssetClass.REIT,
    **dict.fromkeys(CASH_ETFS, AssetClass.CASH),
}
RISKY_ASSET_CLASSES = frozenset({AssetClass.EQUITY, AssetClass.REIT})
DEFENSIVE_ASSET_CLASSES = frozenset({AssetClass.BOND, AssetClass.CASH, AssetClass.GOLD})
BENCHMARK_CLASS_WEIGHTS = {
    AssetClass.EQUITY: 0.45, AssetClass.BOND: 0.25, AssetClass.GOLD: 0.10,
    AssetClass.REIT: 0.05, AssetClass.CASH: 0.15,
}
MIN_ASSET_WEIGHT = 0.0
DEFAULT_ASSET_CAPS = {
    AssetClass.EQUITY: 0.40, AssetClass.REIT: 0.40, AssetClass.BOND: 0.40,
    AssetClass.GOLD: 0.40, AssetClass.CASH: 0.70,
}
MAX_ASSET_CAPS = dict.fromkeys(RISKY_ASSET_CLASSES, 0.40) | dict.fromkeys(DEFENSIVE_ASSET_CLASSES, 0.70)
ASSET_CAP_OVERRIDES = {"TLT": (AssetClass.BOND, 0.70)}
EQUITY_PROXIES = ("SPY", "0050.TW", "0051.TW")
BOND_PROXIES = ("IEF", "TLT")

DEFAULT_RISK_FREE_RATE = 0.04
DEFAULT_TAU = 0.05
DEFAULT_RANDOM_SEED = 42
DEFAULT_INTEGRATION_MODE = "regime"
DEFAULT_HISTORY_YEARS = 6
DEFAULT_MONTHLY_TRAINING_PERIODS = 20
DEFAULT_QUARTERLY_TRAINING_PERIODS = 10
MIN_MONTHLY_TRAINING_PERIODS = 12
MAX_MONTHLY_TRAINING_PERIODS = 120
DEFAULT_BACKTEST_YEARS = 5
DEFAULT_INITIAL_CASH = 1_000_000.0
DEFAULT_TRANSACTION_COST_RATE = 0.0015
DEFAULT_MIN_ORDER_VALUE_USD = 50
TRADING_DAYS = 252
MAX_DAILY_PRICE_MOVE = 0.30
QUOTE_MAX_AGE = timedelta(minutes=5)


class RiskLimits(NamedTuple):
    max_risky_weight: float
    min_defensive_weight: float
    rebalance_band: float


KYC_RISK_LIMITS = {
    "Red": RiskLimits(0.30, 0.40, 0.02),
    "Yellow": RiskLimits(0.60, 0.25, 0.03),
    "Green": RiskLimits(0.85, 0.10, 0.05),
}
KYC_VOLATILITY_CAPS = {"Low": 0.08, "Moderate": 0.14, "High": 0.20}


def asset_class(ticker: str, overrides: Mapping[str, AssetClass | str] | None = None) -> AssetClass:
    """Classify known tickers and treat unrecognized symbols as equity by default."""
    if overrides is not None and ticker in overrides:
        return AssetClass(overrides[ticker])
    return DEFAULT_ASSET_CLASSES.get(ticker, AssetClass.EQUITY)


def default_asset_cap(ticker: str, kind: AssetClass) -> float:
    override = ASSET_CAP_OVERRIDES.get(ticker)
    return override[1] if override is not None and kind == override[0] else DEFAULT_ASSET_CAPS[kind]


def benchmark_weights(
    tickers: Sequence[str], overrides: Mapping[str, AssetClass | str] | None = None,
) -> dict[str, float]:
    """Split class budgets equally and renormalize across represented classes."""
    kinds = {ticker: asset_class(ticker, overrides) for ticker in tickers}
    counts = Counter(kinds.values())
    raw = {ticker: BENCHMARK_CLASS_WEIGHTS[kind] / counts[kind] for ticker, kind in kinds.items()}
    total = fsum(raw.values())
    return {ticker: weight / total for ticker, weight in raw.items()}


def parse_symbols(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(part.upper() for part in re.split(r"[,\s，]+", text.strip()) if part))


def valid_symbols(symbols: Sequence[str]) -> bool:
    return len(symbols) >= 2 and all(re.fullmatch(r"[A-Z0-9][A-Z0-9.\-=^]*", symbol) for symbol in symbols)
