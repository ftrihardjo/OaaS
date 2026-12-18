"""Persist forecast evaluations and shadow plan comparisons."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "7f4a9c1e2b30"
down_revision: str | Sequence[str] | None = "7b6f1c2d9e10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_TABLES = ("evaluation_runs", "evaluation_metrics", "shadow_plan_comparisons")


def upgrade() -> None:
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("request_key", sa.String(length=128), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("baseline_version", sa.String(length=128), nullable=False),
        sa.Column("horizon", sa.Integer(), nullable=False),
        sa.Column("min_train", sa.Integer(), nullable=False),
        sa.Column("step", sa.Integer(), nullable=False),
        sa.Column("level", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("series_count", sa.Integer(), nullable=False),
        sa.Column("diagnostics", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.String(length=1024), nullable=True),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_evaluation_runs")),
        sa.UniqueConstraint("tenant_id", "input_hash", "request_key", name=op.f("uq_evaluation_runs_request")),
    )
    op.create_index("ix_evaluation_runs_tenant_id", "evaluation_runs", ["tenant_id"])
    op.create_index("ix_evaluation_runs_tenant_created", "evaluation_runs", ["tenant_id", "created_at"])

    op.create_table(
        "evaluation_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("evaluation_run_id", sa.Integer(), nullable=False),
        sa.Column("sku_code", sa.String(length=64), nullable=False),
        sa.Column("location_code", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("pinball", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("coverage", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("mae", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("bias", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("n_origins", sa.Integer(), nullable=False),
        sa.Column("n_observations", sa.Integer(), nullable=False),
        sa.Column("level", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=False),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["evaluation_run_id"], ["evaluation_runs.id"], name=op.f("fk_evaluation_metrics_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_evaluation_metrics")),
        sa.UniqueConstraint(
            "tenant_id",
            "evaluation_run_id",
            "sku_code",
            "location_code",
            "model_name",
            name=op.f("uq_evaluation_metrics_series_model"),
        ),
    )
    op.create_index("ix_evaluation_metrics_tenant_id", "evaluation_metrics", ["tenant_id"])
    op.create_index("ix_evaluation_metrics_run", "evaluation_metrics", ["tenant_id", "evaluation_run_id"])

    op.create_table(
        "shadow_plan_comparisons",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("evaluation_run_id", sa.Integer(), nullable=False),
        sa.Column("cutoff", sa.Date(), nullable=False),
        sa.Column("sku_code", sa.String(length=64), nullable=False),
        sa.Column("location_code", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("baseline_name", sa.String(length=128), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("diagnostics", sa.JSON(), nullable=False),
        sa.Column("tenant_id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["evaluation_run_id"], ["evaluation_runs.id"], name=op.f("fk_shadow_comparisons_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_shadow_plan_comparisons")),
        sa.UniqueConstraint(
            "tenant_id",
            "evaluation_run_id",
            "cutoff",
            "sku_code",
            "location_code",
            name=op.f("uq_shadow_comparisons_cutoff_series"),
        ),
    )
    op.create_index("ix_shadow_plan_comparisons_tenant_id", "shadow_plan_comparisons", ["tenant_id"])
    op.create_index("ix_shadow_plan_comparisons_run", "shadow_plan_comparisons", ["tenant_id", "evaluation_run_id"])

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

    op.drop_index("ix_shadow_plan_comparisons_run", table_name="shadow_plan_comparisons")
    op.drop_index("ix_shadow_plan_comparisons_tenant_id", table_name="shadow_plan_comparisons")
    op.drop_table("shadow_plan_comparisons")
    op.drop_index("ix_evaluation_metrics_run", table_name="evaluation_metrics")
    op.drop_index("ix_evaluation_metrics_tenant_id", table_name="evaluation_metrics")
    op.drop_table("evaluation_metrics")
    op.drop_index("ix_evaluation_runs_tenant_created", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_tenant_id", table_name="evaluation_runs")
    op.drop_table("evaluation_runs")
