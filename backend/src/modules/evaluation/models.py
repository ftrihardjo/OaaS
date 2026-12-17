"""Persistence for reproducible forecast backtests and shadow evaluations."""

from datetime import date

from sqlalchemy import JSON, Date, ForeignKey, Integer, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ...infrastructure.database.models import TenantMixin, TimestampMixin
from ...infrastructure.database.session import Base

RATIO = Numeric(10, 6, asdecimal=False)


class EvaluationRun(Base, TenantMixin, TimestampMixin):
    __tablename__ = "evaluation_runs"
    __table_args__ = (UniqueConstraint("tenant_id", "input_hash", "request_key"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    request_key: Mapped[str] = mapped_column(String(128), nullable=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    baseline_version: Mapped[str] = mapped_column(String(128), nullable=False)
    horizon: Mapped[int] = mapped_column(Integer, nullable=False)
    min_train: Mapped[int] = mapped_column(Integer, nullable=False)
    step: Mapped[int] = mapped_column(Integer, nullable=False)
    level: Mapped[float] = mapped_column(RATIO, nullable=False)
    series_count: Mapped[int] = mapped_column(Integer, nullable=False)
    diagnostics: Mapped[dict] = mapped_column(JSON, default_factory=dict)
    error_message: Mapped[str | None] = mapped_column(String(1024), default=None)


class EvaluationMetric(Base, TenantMixin, TimestampMixin):
    __tablename__ = "evaluation_metrics"
    __table_args__ = (UniqueConstraint("tenant_id", "evaluation_run_id", "sku_code", "location_code", "model_name"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    evaluation_run_id: Mapped[int] = mapped_column(ForeignKey("evaluation_runs.id"), nullable=False)
    sku_code: Mapped[str] = mapped_column(String(64), nullable=False)
    location_code: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    pinball: Mapped[float] = mapped_column(RATIO, nullable=False)
    coverage: Mapped[float] = mapped_column(RATIO, nullable=False)
    mae: Mapped[float] = mapped_column(RATIO, nullable=False)
    bias: Mapped[float] = mapped_column(RATIO, nullable=False)
    n_origins: Mapped[int] = mapped_column(Integer, nullable=False)
    n_observations: Mapped[int] = mapped_column(Integer, nullable=False)
    level: Mapped[float] = mapped_column(RATIO, nullable=False)


class ShadowPlanComparison(Base, TenantMixin, TimestampMixin):
    __tablename__ = "shadow_plan_comparisons"
    __table_args__ = (UniqueConstraint("tenant_id", "evaluation_run_id", "cutoff", "sku_code", "location_code"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    evaluation_run_id: Mapped[int] = mapped_column(ForeignKey("evaluation_runs.id"), nullable=False)
    cutoff: Mapped[date] = mapped_column(Date, nullable=False)
    sku_code: Mapped[str] = mapped_column(String(64), nullable=False)
    location_code: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    baseline_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, default_factory=dict)
    diagnostics: Mapped[dict] = mapped_column(JSON, default_factory=dict)
