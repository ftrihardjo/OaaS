"""Persisted CSV import runs and row-level data-quality rejections."""

from __future__ import annotations

from sqlalchemy import JSON, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ...infrastructure.database.models import TenantMixin, TimestampMixin
from ...infrastructure.database.session import Base


class ImportRun(Base, TenantMixin, TimestampMixin):
    __tablename__ = "import_runs"
    __table_args__ = (
        UniqueConstraint("tenant_id", "kind", "source_hash"),
        Index("ix_import_runs_tenant_created", "tenant_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    kind: Mapped[str] = mapped_column(String(length=64), nullable=False)
    source_hash: Mapped[str] = mapped_column(String(length=64), nullable=False)
    status: Mapped[str] = mapped_column(String(length=32), nullable=False)
    accepted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    accepted_rows: Mapped[list[dict]] = mapped_column(JSON, nullable=False, default_factory=list)
    source_name: Mapped[str | None] = mapped_column(String(length=255), default=None)


class ImportRejectedRow(Base, TenantMixin, TimestampMixin):
    __tablename__ = "import_rejected_rows"
    __table_args__ = (Index("ix_import_rejected_rows_run_line", "tenant_id", "import_run_id", "line"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    import_run_id: Mapped[int] = mapped_column(ForeignKey("import_runs.id", ondelete="CASCADE"), nullable=False)
    line: Mapped[int] = mapped_column(Integer, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    raw_row: Mapped[dict | None] = mapped_column(JSON, default=None)
