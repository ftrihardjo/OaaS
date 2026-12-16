"""Persisted planning runs, review actions, and forecast artifacts."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "68390aa060e2"
down_revision: str | Sequence[str] | None = "catalog_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_TABLES = ("plan_runs", "plan_actions", "forecast_artifacts", "plan_audit_events")


def upgrade() -> None:
    op.create_table(
        "plan_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("horizon_weeks", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("scenario_seed", sa.Integer(), nullable=False),
        sa.Column("scenario_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("objective", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=True),
        sa.Column("best_bound", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=True),
        sa.Column("lp_objective", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=True),
        sa.Column("gap", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column("solver_seconds", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("wall_seconds", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("beats_baseline", sa.Boolean(), nullable=True),
        sa.Column("baseline_note", sa.String(length=512), nullable=True),
        sa.Column("cash_duals", sa.JSON(), nullable=False),
        sa.Column("payment_prices", sa.JSON(), nullable=False),
        sa.Column("ledger_capacity", sa.JSON(), nullable=False),
        sa.Column("diagnostics", sa.JSON(), nullable=False),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_plan_runs")),
        sa.UniqueConstraint("tenant_id", "input_hash", "scenario_seed", "model_version", name=op.f("uq_plan_runs_tenant_id")),
    )
    op.create_index("ix_plan_runs_tenant_id", "plan_runs", ["tenant_id"])
    op.create_index("ix_plan_runs_tenant_created", "plan_runs", ["tenant_id", "created_at"])

    op.create_table(
        "plan_actions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("plan_run_id", sa.Integer(), nullable=False),
        sa.Column("sku_code", sa.String(length=64), nullable=False),
        sa.Column("location_code", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("qty", sa.Integer(), nullable=False),
        sa.Column("value", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False),
        sa.Column("service_level", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("supplier_code", sa.String(length=64), nullable=True),
        sa.Column("tier", sa.Integer(), nullable=True),
        sa.Column("moq", sa.Integer(), nullable=False),
        sa.Column("case_pack", sa.Integer(), nullable=False),
        sa.Column("cash_by_week", sa.JSON(), nullable=False),
        sa.Column("spend", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False),
        sa.Column("qual", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False),
        sa.Column("vol", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False),
        sa.Column("expected_waste", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False),
        sa.Column("sell_through", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column("reduced_cost", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=True),
        sa.Column("is_no_order", sa.Boolean(), nullable=False),
        sa.Column("gate_state", sa.String(length=32), nullable=False),
        sa.Column("review_state", sa.String(length=16), nullable=False),
        sa.Column("edited_qty", sa.Integer(), nullable=True),
        sa.Column("rejection_reason", sa.String(length=512), nullable=True),
        sa.Column("explanation", sa.JSON(), nullable=False),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["plan_run_id"], ["plan_runs.id"], name=op.f("fk_plan_actions_plan_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_plan_actions")),
        sa.UniqueConstraint("tenant_id", "plan_run_id", "sku_code", "location_code", name=op.f("uq_plan_actions_tenant_id")),
    )
    op.create_index("ix_plan_actions_tenant_id", "plan_actions", ["tenant_id"])
    op.create_index("ix_plan_actions_run_state", "plan_actions", ["tenant_id", "plan_run_id", "review_state"])

    op.create_table(
        "forecast_artifacts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("plan_run_id", sa.Integer(), nullable=False),
        sa.Column("sku_code", sa.String(length=64), nullable=False),
        sa.Column("location_code", sa.String(length=64), nullable=False),
        sa.Column("history_periods", sa.Integer(), nullable=False),
        sa.Column("horizon_weeks", sa.Integer(), nullable=False),
        sa.Column("method", sa.String(length=64), nullable=False),
        sa.Column("fallback_state", sa.String(length=32), nullable=False),
        sa.Column("data_hash", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("values", sa.JSON(), nullable=False),
        sa.Column("lower", sa.JSON(), nullable=False),
        sa.Column("upper", sa.JSON(), nullable=False),
        sa.Column("interval_level", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column("interval_label", sa.String(length=128), nullable=False),
        sa.Column("gate_state", sa.String(length=32), nullable=False),
        sa.Column("backtest", sa.JSON(), nullable=False),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["plan_run_id"], ["plan_runs.id"], name=op.f("fk_forecast_artifacts_plan_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_forecast_artifacts")),
        sa.UniqueConstraint(
            "tenant_id",
            "plan_run_id",
            "sku_code",
            "location_code",
            name=op.f("uq_forecast_artifacts_tenant_id"),
        ),
    )
    op.create_index("ix_forecast_artifacts_tenant_id", "forecast_artifacts", ["tenant_id"])

    op.create_table(
        "plan_audit_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("plan_run_id", sa.Integer(), nullable=False),
        sa.Column("event", sa.String(length=32), nullable=False),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("action_id", sa.Integer(), nullable=True),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["plan_run_id"], ["plan_runs.id"], name=op.f("fk_plan_audit_events_plan_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_plan_audit_events")),
    )
    op.create_index("ix_plan_audit_events_tenant_id", "plan_audit_events", ["tenant_id"])
    op.create_index("ix_plan_audit_events_run_created", "plan_audit_events", ["tenant_id", "plan_run_id", "created_at"])

    for table in TENANT_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {table} "
            "USING (tenant_id = current_setting('app.tenant_id')::uuid) "
            "WITH CHECK (tenant_id = current_setting('app.tenant_id')::uuid)"
        )


def downgrade() -> None:
    for table in TENANT_TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")

    op.drop_index("ix_plan_audit_events_run_created", table_name="plan_audit_events")
    op.drop_index("ix_plan_audit_events_tenant_id", table_name="plan_audit_events")
    op.drop_table("plan_audit_events")
    op.drop_index("ix_forecast_artifacts_tenant_id", table_name="forecast_artifacts")
    op.drop_table("forecast_artifacts")
    op.drop_index("ix_plan_actions_run_state", table_name="plan_actions")
    op.drop_index("ix_plan_actions_tenant_id", table_name="plan_actions")
    op.drop_table("plan_actions")
    op.drop_index("ix_plan_runs_tenant_created", table_name="plan_runs")
    op.drop_index("ix_plan_runs_tenant_id", table_name="plan_runs")
    op.drop_table("plan_runs")
