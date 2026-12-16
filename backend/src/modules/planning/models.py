"""Plan persistence and the action queue (plan Phase 1; Manus P0 items 1, 2, 4, 6)."""

from datetime import date

from sqlalchemy import JSON, Boolean, Date, ForeignKey, Integer, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ...engine.explain import INTERVAL_LABEL
from ...infrastructure.database.models import TenantMixin, TimestampMixin
from ...infrastructure.database.session import Base

MONEY = Numeric(18, 4, asdecimal=False)
RATIO = Numeric(10, 6, asdecimal=False)


class PlanRun(Base, TenantMixin, TimestampMixin):
    __tablename__ = "plan_runs"
    __table_args__ = (UniqueConstraint("tenant_id", "input_hash", "scenario_seed", "model_version"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    horizon_weeks: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    scenario_seed: Mapped[int] = mapped_column(Integer, nullable=False)
    scenario_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    objective: Mapped[float | None] = mapped_column(MONEY, default=None)
    best_bound: Mapped[float | None] = mapped_column(MONEY, default=None)
    lp_objective: Mapped[float | None] = mapped_column(MONEY, default=None)
    gap: Mapped[float | None] = mapped_column(RATIO, default=None)
    solver_seconds: Mapped[float] = mapped_column(RATIO, default=0.0)
    wall_seconds: Mapped[float] = mapped_column(RATIO, default=0.0)
    beats_baseline: Mapped[bool | None] = mapped_column(Boolean, default=None)
    baseline_note: Mapped[str | None] = mapped_column(String(512), default=None)
    cash_duals: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    payment_prices: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    ledger_capacity: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    diagnostics: Mapped[list[str]] = mapped_column(JSON, default_factory=list)


class PlanAction(Base, TenantMixin, TimestampMixin):
    __tablename__ = "plan_actions"
    __table_args__ = (UniqueConstraint("tenant_id", "plan_run_id", "sku_code", "location_code"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    plan_run_id: Mapped[int] = mapped_column(ForeignKey("plan_runs.id"), nullable=False)
    sku_code: Mapped[str] = mapped_column(String(64), nullable=False)
    location_code: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    qty: Mapped[int] = mapped_column(Integer, nullable=False)
    value: Mapped[float] = mapped_column(MONEY, nullable=False)
    service_level: Mapped[float] = mapped_column(RATIO, nullable=False)
    supplier_code: Mapped[str | None] = mapped_column(String(64), default=None)
    tier: Mapped[int | None] = mapped_column(Integer, default=None)
    moq: Mapped[int] = mapped_column(Integer, default=0)
    case_pack: Mapped[int] = mapped_column(Integer, default=1)
    cash_by_week: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    spend: Mapped[float] = mapped_column(MONEY, default=0.0)
    qual: Mapped[float] = mapped_column(MONEY, default=0.0)
    vol: Mapped[float] = mapped_column(MONEY, default=0.0)
    expected_waste: Mapped[float] = mapped_column(MONEY, default=0.0)
    sell_through: Mapped[float | None] = mapped_column(RATIO, default=None)
    reduced_cost: Mapped[float | None] = mapped_column(MONEY, default=None)
    is_no_order: Mapped[bool] = mapped_column(Boolean, default=False)
    gate_state: Mapped[str] = mapped_column(String(32), default="ready")
    review_state: Mapped[str] = mapped_column(String(16), default="proposed")
    edited_qty: Mapped[int | None] = mapped_column(Integer, default=None)
    rejection_reason: Mapped[str | None] = mapped_column(String(512), default=None)
    explanation: Mapped[dict] = mapped_column(JSON, default_factory=dict)


class ForecastArtifact(Base, TenantMixin, TimestampMixin):
    __tablename__ = "forecast_artifacts"
    __table_args__ = (UniqueConstraint("tenant_id", "plan_run_id", "sku_code", "location_code"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    plan_run_id: Mapped[int] = mapped_column(ForeignKey("plan_runs.id"), nullable=False)
    sku_code: Mapped[str] = mapped_column(String(64), nullable=False)
    location_code: Mapped[str] = mapped_column(String(64), nullable=False)
    history_periods: Mapped[int] = mapped_column(Integer, nullable=False)
    horizon_weeks: Mapped[int] = mapped_column(Integer, nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    fallback_state: Mapped[str] = mapped_column(String(32), nullable=False)
    data_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    values: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    lower: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    upper: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    interval_level: Mapped[float | None] = mapped_column(RATIO, default=None)
    interval_label: Mapped[str] = mapped_column(String(128), default=INTERVAL_LABEL)
    gate_state: Mapped[str] = mapped_column(String(32), default="ready")
    backtest: Mapped[dict] = mapped_column(JSON, default_factory=dict)


class PlanAuditEvent(Base, TenantMixin, TimestampMixin):
    __tablename__ = "plan_audit_events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    plan_run_id: Mapped[int] = mapped_column(ForeignKey("plan_runs.id"), nullable=False)
    event: Mapped[str] = mapped_column(String(32), nullable=False)
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    action_id: Mapped[int | None] = mapped_column(Integer, default=None)
    payload: Mapped[dict] = mapped_column(JSON, default_factory=dict)
