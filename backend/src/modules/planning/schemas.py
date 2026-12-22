from datetime import date
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..common.schemas import EncodableText


class PlanRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    as_of: date
    horizon_weeks: int
    status: str
    input_hash: str
    model_version: str
    scenario_seed: int
    scenario_fingerprint: str
    objective: float | None
    best_bound: float | None
    lp_objective: float | None
    gap: float | None
    solver_seconds: float
    wall_seconds: float
    beats_baseline: bool | None
    baseline_note: str | None
    cash_duals: list[float]
    payment_prices: list[float]
    ledger_capacity: list[float]
    diagnostics: list[str]


class PlanActionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    plan_run_id: int
    sku_code: str
    location_code: str
    kind: str
    qty: int
    supplier_code: str | None
    tier: int | None
    moq: int
    case_pack: int
    value: float
    cash_by_week: list[float]
    spend: float
    service_level: float
    expected_waste: float
    sell_through: float | None
    reduced_cost: float | None
    is_no_order: bool
    gate_state: str
    review_state: str
    edited_qty: int | None
    rejection_reason: str | None
    explanation: dict


class ForecastArtifactRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    sku_code: str
    location_code: str
    history_periods: int
    horizon_weeks: int
    method: str
    fallback_state: str
    data_hash: str
    model_version: str
    values: list[float]
    lower: list[float]
    upper: list[float]
    interval_level: float | None
    interval_label: str
    gate_state: str
    backtest: dict


class PlanCreateIn(EncodableText):
    """Pilot execution inputs; catalog, inventory, supplier, and cash data are loaded from the tenant DB."""

    as_of: date
    location_code: str = Field(min_length=1, max_length=64)
    demand_history: dict[str, list[float]] = Field(
        min_length=1, description="Daily unit sales per SKU code, oldest first. Not weekly."
    )
    stockout_flags: dict[str, list[bool]] | None = None
    horizon_weeks: int = Field(default=8, ge=1, le=26)
    review_days: int = Field(default=7, ge=1, le=28)
    scenario_seed: int = Field(default=0, ge=0)
    n_scenarios: int = Field(default=32, ge=2, le=256)
    max_points: int = Field(default=12, ge=2, le=64)
    solver_time_limit_seconds: float = Field(default=30.0, gt=0, le=300)
    solver_hard_timeout_seconds: float | None = Field(default=None, gt=0, le=600)

    @model_validator(mode="after")
    def _validate_history(self):
        for sku, values in self.demand_history.items():
            if not sku.strip():
                raise ValueError("demand_history keys must be non-empty SKU codes")
            if len(values) < 2:
                raise ValueError(f"demand history for {sku!r} needs at least two observations")
            if any(not isfinite(value) for value in values):
                raise ValueError(f"demand history for {sku!r} must be finite")
            if any(value < 0 for value in values):
                raise ValueError(f"demand history for {sku!r} cannot be negative")
            flags = (self.stockout_flags or {}).get(sku)
            if flags is not None and len(flags) != len(values):
                raise ValueError(f"stockout flags for {sku!r} must align with demand history")
        unknown_flags = set(self.stockout_flags or {}) - set(self.demand_history)
        if unknown_flags:
            raise ValueError(f"stockout flags contain unknown SKUs: {', '.join(sorted(unknown_flags))}")
        return self


class DecisionIn(EncodableText):
    """Approve and reject preserve the solve; edit voids the solve's optimality/feasibility claim."""

    decision: Literal["approve", "edit", "reject"]
    qty: int | None = Field(default=None, ge=0)
    reason: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _check(self):
        if self.decision == "edit" and self.qty is None:
            raise ValueError("an edit needs a quantity")
        if self.decision == "reject" and not (self.reason or "").strip():
            raise ValueError("a rejection needs a reason")
        return self


class ApproveActionIn(EncodableText):
    """Payload for approving the solver quantity without edits."""

    model_config = ConfigDict(extra="forbid")


class EditActionIn(EncodableText):
    """Payload for approving a merchant-adjusted quantity."""

    model_config = ConfigDict(extra="forbid")

    qty: int = Field(ge=0)


class RejectActionIn(EncodableText):
    """Payload for rejecting an action with a reviewable reason."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1, max_length=512)

    @field_validator("reason")
    @classmethod
    def _reason_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("a rejection needs a reason")
        return value
