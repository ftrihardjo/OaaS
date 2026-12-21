"""Data contracts for the pure engine kernel (dataclasses only; no DB, no FastAPI).

Symbol map (blueprint notation -> field):
  p price | c unit_cost | g leftover_value | h holding_cost | u lost_sale_penalty | e disposal_cost
  ip inventory_position | MOQ moq | case case_pack | MOV mov | F_s fixed_fee
  Options carry the quantities the master MILP needs: V value, cash[W], spend, qual, vol, SL, W_exp, chg, V_r, ST_r.
Sell-through is stored as UNITS sold per scenario (scenario_sold) plus stock_units, because portfolio
sell-through must be a ratio of sums, not a sum of per-SKU ratios.
"""

from __future__ import annotations

import enum
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .quantile import QuantileFunction


class OptionKind(enum.StrEnum):
    NULL = "null"
    REPLENISH = "replenish"
    TRANSFER = "transfer"
    MARKDOWN = "markdown"
    LIQUIDATE = "liquidate"
    BUNDLE = "bundle"


class PlanStatus(enum.StrEnum):
    OPTIMAL = "optimal"
    FEASIBLE = "feasible"  # incumbent found, gap not closed (time limit)
    INFEASIBLE = "infeasible"
    TIMEOUT = "timeout"  # no incumbent
    ERROR = "error"
    KILLED = "killed"  # runner hard fence: child terminated before reporting
    MEMORY_CAP = "memory_cap"  # child hit RLIMIT_AS (or was OOM-killed)
    CASH_SHORT = "cash_short"  # CC_t < 0 before buying anything: report, do not solve


# --------------------------------------------------------------------------- SKU economics
@dataclass(frozen=True)
class SkuEconomics:
    price: float  # p
    unit_cost: float  # c (list cost; tier price is applied by the option generator)
    leftover_value: float = 0.0  # g: value of a unit left over (~c if recurring, salvage if perishable)
    holding_cost: float = 0.0  # h per unit per cycle
    lost_sale_penalty: float = 0.0  # u
    disposal_cost: float = 0.0  # e per expired unit (perishables)
    inventory_position: float = 0.0  # ip = on hand + pipeline - backorders

    def __post_init__(self) -> None:
        if not np.isfinite(self.price) or not self.price > 0:
            raise ValueError("price must be positive and finite")
        # inventory_position may be negative (backorders); every other quantity is a
        # magnitude, so a non-finite value (inf, nan) must fail before the optimizer.
        for name in (
            "unit_cost",
            "holding_cost",
            "lost_sale_penalty",
            "disposal_cost",
            "leftover_value",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative and finite")
        if not np.isfinite(self.inventory_position):
            raise ValueError("inventory_position must be finite")

    @property
    def unit_margin(self) -> float:
        return self.price - self.unit_cost


@dataclass(frozen=True)
class ShelfLifeSpec:
    life_at_receipt_days: int  # guaranteed remaining life at receipt (not the order lead time)
    min_remaining_days: int = 0  # l_min promised to customers

    @property
    def sellable_window(self) -> int:  # W = life - l_min; W <= 0 voids the option
        return int(self.life_at_receipt_days - self.min_remaining_days)


@dataclass(frozen=True)
class Lot:
    """Stock that exists (or is already ordered): `units` sellable from day `available_from`,
    for `sellable_days` days (net of the minimum-remaining-life promise)."""

    units: float
    available_from: int = 0
    sellable_days: int = 1

    def __post_init__(self) -> None:
        if self.units < 0 or self.available_from < 0 or self.sellable_days < 0:
            raise ValueError("lot fields must be non-negative")


# --------------------------------------------------------------------------- supplier rules
@dataclass(frozen=True)
class PriceTier:
    min_qualifying: float  # b_{s,tau}: qualifying volume (or spend) needed
    unit_discount: float = 0.0  # fraction off list cost


@dataclass(frozen=True)
class SkuSupply:
    sku: str
    supplier: str
    moq: int = 0
    case_pack: int = 1

    def __post_init__(self) -> None:
        if self.case_pack < 1 or self.moq < 0:
            raise ValueError("case_pack must be >= 1 and moq >= 0")


@dataclass(frozen=True, eq=False)
class SupplierTerms:
    supplier: str
    mov: float = 0.0  # minimum order value
    fixed_fee: float = 0.0  # F_s
    payment_term_weeks: int = 0
    tiers: tuple[PriceTier, ...] = (PriceTier(0.0, 0.0),)
    lead_time: QuantileFunction | None = None  # days, from leadtime.py or synth

    def require_lead_time(self) -> QuantileFunction:
        if self.lead_time is None:
            raise ValueError(f"supplier {self.supplier!r} has no lead-time quantile function")
        return self.lead_time


@dataclass(frozen=True)
class CashInputs:
    opening_cash: float
    min_balance: float
    inflows: np.ndarray  # I_t conservative expected inflow per week
    payables: np.ndarray  # Pay_t already committed per week

    def __post_init__(self) -> None:
        if np.shape(self.inflows) != np.shape(self.payables):
            raise ValueError("inflows and payables must have the same length")

    @property
    def capacity(self) -> np.ndarray:
        """CC_t = Cash0 - minbal + sum_{pi<=t} I_pi - sum_{pi<=t} Pay_pi  (cumulative ledger)."""
        return self.opening_cash - self.min_balance + np.cumsum(self.inflows) - np.cumsum(self.payables)


# --------------------------------------------------------------------------- scenarios
@dataclass(frozen=True, eq=False)
class ScenarioSet:
    keys: tuple[str, ...]  # SKU keys, column order of the arrays below
    daily: np.ndarray  # (R, N, H) float32 demand paths
    lead_days: np.ndarray  # (R, N) int32 lead time in days
    weights: np.ndarray  # (R,) probabilities, sum to 1
    seed: int = 0
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        daily = np.asarray(self.daily)
        lead_days = np.asarray(self.lead_days)
        weights = np.asarray(self.weights, dtype=float)
        if daily.ndim != 3:
            raise ValueError("daily must be a 3-D array (scenarios, skus, days)")
        n_scenarios, n_skus, horizon = daily.shape
        if n_scenarios < 1 or n_skus < 1 or horizon < 1:
            raise ValueError("ScenarioSet needs at least one scenario, SKU and day")
        if not np.all(np.isfinite(daily)):
            raise ValueError("daily demand must be finite")
        if np.any(daily < 0):
            raise ValueError("daily demand must be non-negative")
        if lead_days.shape != (n_scenarios, n_skus) or weights.shape != (n_scenarios,) or len(self.keys) != n_skus:
            raise ValueError("inconsistent ScenarioSet shapes")
        if not np.all(np.isfinite(lead_days)):
            raise ValueError("lead_days must be finite")
        if np.any(lead_days < 0):
            raise ValueError("lead_days must be non-negative")
        if np.any(lead_days > horizon):
            raise ValueError("lead_days must not exceed the scenario horizon")
        if np.any(lead_days != np.rint(lead_days)):
            raise ValueError("lead_days must be whole days")
        if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
            raise ValueError("weights must be non-negative and sum to 1")
        object.__setattr__(self, "daily", daily)
        object.__setattr__(self, "lead_days", lead_days)
        object.__setattr__(self, "weights", weights)

    @property
    def n_scenarios(self) -> int:
        return int(self.daily.shape[0])

    @property
    def n_skus(self) -> int:
        return int(self.daily.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.daily.shape[2])

    def index(self, key: str) -> int:
        return self.keys.index(key)

    def subset(
        self, idx: Sequence[int], weights: ArrayLike | None = None, meta: Mapping[str, Any] | None = None
    ) -> ScenarioSet:
        rows = np.asarray(idx, dtype=int)
        w = self.weights[rows] if weights is None else np.asarray(weights, dtype=float)
        return ScenarioSet(
            self.keys, self.daily[rows], self.lead_days[rows], w / w.sum(), self.seed, {**self.meta, **(meta or {})}
        )

    def fingerprint(self) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update("|".join(self.keys).encode())
        for a in (self.daily, self.lead_days, self.weights):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


# --------------------------------------------------------------------------- options and plan result
@dataclass(frozen=True, eq=False)
class Option:
    sku: str
    kind: OptionKind = OptionKind.REPLENISH
    supplier: str | None = None
    tier: int | None = None
    qty: int = 0
    value: float = 0.0  # V_o expected net value
    cash: np.ndarray = field(default_factory=lambda: np.zeros(1))  # cash[W]; outflow > 0, inflow < 0
    spend: float = 0.0  # purchase spend (MOV checks)
    qual: float = 0.0  # qualifying volume (tier checks)
    vol: float = 0.0  # storage / transport volume
    service_level: float = 1.0  # SL_o
    expected_waste: float = 0.0  # W_exp
    price_change: int = 0  # chg
    scenario_margin: np.ndarray | None = None  # V_r (R,)
    scenario_sold: np.ndarray | None = None  # units sold per scenario (R,)
    stock_units: float = 0.0  # units available to sell under this option
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.qty < 0:
            raise ValueError("qty must be non-negative")
        object.__setattr__(self, "cash", np.asarray(self.cash, dtype=float))
        if not (np.isfinite(self.value) and np.all(np.isfinite(self.cash))):
            raise ValueError("value and cash must be finite")
        if not 0.0 <= self.service_level <= 1.0 + 1e-9:
            raise ValueError("service_level must be in [0, 1]")
        if (
            self.scenario_margin is not None
            and self.scenario_sold is not None
            and np.shape(self.scenario_margin) != np.shape(self.scenario_sold)
        ):
            raise ValueError("scenario_margin and scenario_sold must have the same shape")

    @property
    def is_null(self) -> bool:
        return self.kind is OptionKind.NULL or (self.qty == 0 and self.kind is OptionKind.REPLENISH)

    @property
    def cum_cash(self) -> np.ndarray:
        return np.cumsum(self.cash)

    @property
    def sell_through_r(self) -> np.ndarray | None:
        """Per-scenario sell-through ratio (for display only; the MILP should use scenario_sold)."""
        if self.scenario_sold is None or self.stock_units <= 0:
            return None
        return self.scenario_sold / self.stock_units

    @classmethod
    def null(cls, sku: str, weeks: int = 1, service_level: float = 0.0) -> Option:
        return cls(sku=sku, kind=OptionKind.NULL, cash=np.zeros(weeks), service_level=service_level)


@dataclass(frozen=True, eq=False)
class PlanResult:
    status: PlanStatus
    objective: float | None = None
    best_bound: float | None = None
    chosen: Mapping[str, Option] = field(default_factory=dict)  # sku -> selected option
    cash_duals: np.ndarray | None = None  # lambda_t >= 0
    reduced_costs: Mapping[tuple[str, int], float] = field(default_factory=dict)
    solver_seconds: float = 0.0
    input_hash: str = ""
    diagnostics: tuple[str, ...] = ()
    model_version: str = ""  # bumps when the model math changes (§12.8)
    wall_seconds: float = 0.0  # runner total incl. spawn; solver_seconds is HiGHS only
    lp_objective: float | None = None  # LP-relaxation optimum from the duals pass (>= MIP)

    @property
    def gap(self) -> float | None:
        if self.objective is None or self.best_bound is None:
            return None
        return abs(self.best_bound - self.objective) / max(1.0, abs(self.objective))

    @property
    def payment_prices(self) -> np.ndarray | None:
        """Lambda_tau = sum_{t >= tau} lambda_t: price of a cash outflow in week tau (cumulative ledger)."""
        if self.cash_duals is None:
            return None
        return np.cumsum(self.cash_duals[::-1])[::-1]
