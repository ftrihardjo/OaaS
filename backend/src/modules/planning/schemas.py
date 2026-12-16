from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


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


class DecisionIn(BaseModel):
    """Approve and reject preserve the solve; edit voids its optimality/feasibility claim."""

    decision: Literal["approve", "edit", "reject"]
    qty: int | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.decision == "edit" and self.qty is None:
            raise ValueError("an edit needs a quantity")
        if self.decision == "reject" and not (self.reason or "").strip():
            raise ValueError("a rejection needs a reason")
        return self