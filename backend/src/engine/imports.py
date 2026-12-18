"""Canonical import contracts and data-quality gates (plan Phase 1, blueprint §3).

Pure validation: no DB, no IO. CSV/connector adapters parse rows into these contracts, validate
them, and only then upsert. A failed gate yields an explicit insufficient-data state with a
conservative fallback -- never false precision. Hard blockers (no cost, no supplier, no lead time,
bad pack) skip the SKU; short history falls back to a wide hierarchical prior; discontinued SKUs
get a rule-zero with a revive check.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import numpy as np

MIN_HISTORY_DAYS = 56  # 8 weeks: the blueprint §4.1 new-SKU cutoff


class GateState(StrEnum):
    READY = "ready"
    INSUFFICIENT_HISTORY = "insufficient_history"
    STOCKOUT_CONTAMINATED = "stockout_contaminated"
    MISSING_COST = "missing_cost"
    MISSING_SUPPLIER = "missing_supplier"
    MISSING_LEAD_TIME = "missing_lead_time"
    INVALID_PACK = "invalid_pack"
    DISCONTINUED = "discontinued"


class Fallback(StrEnum):
    NONE = "none"
    PRIOR_WIDE = "prior_wide_quantiles"  # new SKU: category/price-band prior, wide quantiles, flagged
    SKIP = "skip_no_recommendation"  # hard blocker: cannot price the SKU honestly
    RULE_ZERO = "rule_zero_with_revive_check"  # discontinued / out of season


@dataclass(frozen=True)
class GateResult:
    state: GateState
    reasons: tuple[str, ...]
    fallback: Fallback

    @property
    def ready(self) -> bool:
        return self.state is GateState.READY


def gate_sku(
    *,
    history_days: int,
    cost: float | None,
    supplier: str | None,
    moq: int,
    case_pack: int,
    lead_time_days: float | None,
    discontinued: bool = False,
    stockout_contaminated: bool = False,
) -> GateResult:
    """Decide whether a SKU-location can be planned, and the conservative fallback if not.

    Hard blockers are checked first (they make any recommendation dishonest), then the
    discontinued rule, then minimum history. READY means the optimizer may run on it.
    """
    if cost is None or not np.isfinite(cost) or cost <= 0:
        return GateResult(GateState.MISSING_COST, ("unit cost missing or non-positive",), Fallback.SKIP)
    if not supplier:
        return GateResult(GateState.MISSING_SUPPLIER, ("no supplier linked",), Fallback.SKIP)
    if lead_time_days is None or not np.isfinite(lead_time_days) or lead_time_days < 0:
        return GateResult(GateState.MISSING_LEAD_TIME, ("lead time missing or negative",), Fallback.SKIP)
    if case_pack < 1 or moq < 0:
        return GateResult(GateState.INVALID_PACK, ("case_pack must be >= 1 and moq >= 0",), Fallback.SKIP)
    if discontinued:
        return GateResult(GateState.DISCONTINUED, ("discontinued or out of season",), Fallback.RULE_ZERO)
    if stockout_contaminated:
        return GateResult(
            GateState.STOCKOUT_CONTAMINATED,
            ("demand history contains stockout periods",),
            Fallback.PRIOR_WIDE,
        )
    if history_days < MIN_HISTORY_DAYS:
        return GateResult(
            GateState.INSUFFICIENT_HISTORY,
            (f"{history_days}d of history < {MIN_HISTORY_DAYS}d minimum",),
            Fallback.PRIOR_WIDE,
        )
    return GateResult(GateState.READY, (), Fallback.NONE)


def _nonempty(name: str, value: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _finite_nonneg(name: str, value: float) -> None:
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class SkuImport:
    sku: str
    location: str
    price: float
    unit_cost: float | None = None
    leftover_value: float = 0.0
    holding_cost: float = 0.0
    lost_sale_penalty: float = 0.0
    disposal_cost: float = 0.0
    inventory_position: float = 0.0
    discontinued: bool = False

    def validate(self) -> None:
        _nonempty("sku", self.sku)
        _nonempty("location", self.location)
        if not np.isfinite(self.price) or self.price <= 0:
            raise ValueError("price must be finite and positive")
        if self.unit_cost is not None and (not np.isfinite(self.unit_cost) or self.unit_cost <= 0):
            raise ValueError("unit_cost, when given, must be finite and positive")
        for name in ("leftover_value", "holding_cost", "lost_sale_penalty", "disposal_cost"):
            _finite_nonneg(name, getattr(self, name))
        if not np.isfinite(self.inventory_position):
            raise ValueError("inventory_position must be finite")


@dataclass(frozen=True)
class SupplierTermsImport:
    sku: str
    supplier: str
    moq: int = 0
    case_pack: int = 1
    stated_lead_time_days: float | None = None
    unit_cost: float | None = None
    payment_term_weeks: int = 0

    def validate(self) -> None:
        _nonempty("sku", self.sku)
        _nonempty("supplier", self.supplier)
        if self.case_pack < 1:
            raise ValueError("case_pack must be >= 1")
        if self.moq < 0:
            raise ValueError("moq must be >= 0")
        if self.payment_term_weeks < 0:
            raise ValueError("payment_term_weeks must be >= 0")
        if self.stated_lead_time_days is not None:
            _finite_nonneg("stated_lead_time_days", self.stated_lead_time_days)
        if self.unit_cost is not None and (not np.isfinite(self.unit_cost) or self.unit_cost <= 0):
            raise ValueError("unit_cost, when given, must be finite and positive")


@dataclass(frozen=True)
class CashBudgetImport:
    opening_cash: float
    min_balance: float = 0.0
    inflows: tuple[float, ...] = ()
    payables: tuple[float, ...] = ()

    def validate(self) -> None:
        if not np.isfinite(self.opening_cash):
            raise ValueError("opening_cash must be finite")
        _finite_nonneg("min_balance", self.min_balance)
        if len(self.inflows) != len(self.payables):
            raise ValueError("inflows and payables must span the same weeks")
        for name, seq in (("inflows", self.inflows), ("payables", self.payables)):
            for x in seq:
                _finite_nonneg(name, x)


@dataclass(frozen=True)
class OpenPoImport:
    sku: str
    supplier: str
    qty: int
    unit_cost: float
    due_week: int

    def validate(self) -> None:
        _nonempty("sku", self.sku)
        _nonempty("supplier", self.supplier)
        if self.qty <= 0:
            raise ValueError("qty must be positive")
        if not np.isfinite(self.unit_cost) or self.unit_cost <= 0:
            raise ValueError("unit_cost must be finite and positive")
        if self.due_week < 0:
            raise ValueError("due_week must be >= 0")


@dataclass(frozen=True)
class InventorySnapshotImport:
    sku: str
    location: str
    on_hand: int
    as_of: str  # ISO date
    stockout: bool = False

    def validate(self) -> None:
        _nonempty("sku", self.sku)
        _nonempty("location", self.location)
        _nonempty("as_of", self.as_of)
        if self.on_hand < 0:
            raise ValueError("on_hand must be >= 0")


@dataclass(frozen=True)
class LocationImport:
    code: str
    name: str
    kind: str = "warehouse"
    parent_code: str | None = None

    def validate(self) -> None:
        _nonempty("code", self.code)
        _nonempty("name", self.name)
        _nonempty("kind", self.kind)
        if self.parent_code is not None:
            _nonempty("parent_code", self.parent_code)


@dataclass(frozen=True)
class SupplierPriceBreakImport:
    sku: str
    supplier: str
    min_qty: int
    unit_cost: float

    def validate(self) -> None:
        _nonempty("sku", self.sku)
        _nonempty("supplier", self.supplier)
        if self.min_qty < 1:
            raise ValueError("min_qty must be >= 1")
        if not np.isfinite(self.unit_cost) or self.unit_cost <= 0:
            raise ValueError("unit_cost must be finite and positive")


@dataclass(frozen=True)
class SupplierOrderTierImport:
    supplier: str
    tier: int
    min_qualifying: float
    unit_discount: float = 0.0

    def validate(self) -> None:
        _nonempty("supplier", self.supplier)
        if self.tier < 0:
            raise ValueError("tier must be >= 0")
        _finite_nonneg("min_qualifying", self.min_qualifying)
        _finite_nonneg("unit_discount", self.unit_discount)


@dataclass(frozen=True)
class DemandHistoryImport:
    sku: str
    location: str
    as_of: str
    demand: float
    stockout: bool = False

    def validate(self) -> None:
        _nonempty("sku", self.sku)
        _nonempty("location", self.location)
        try:
            date.fromisoformat(self.as_of)
        except ValueError as error:
            raise ValueError(f"as_of must be an ISO date: {error}") from error
        _finite_nonneg("demand", self.demand)
