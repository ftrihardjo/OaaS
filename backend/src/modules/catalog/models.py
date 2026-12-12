"""Canonical catalog models (blueprint §3 / §12). FK-only for now; relationships added with CRUD.

Money is Numeric(asdecimal=False) -> float to match the engine. Every table is tenant-scoped
(TenantMixin) and carries a tenant-prefixed unique key. Tables are auto-discovered by
database/registry.py, so Alembic autogenerate sees them without manual registration.
"""

from datetime import date

from sqlalchemy import JSON, Boolean, Date, ForeignKey, Integer, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ...infrastructure.database.models import SoftDeleteMixin, TenantMixin, TimestampMixin
from ...infrastructure.database.session import Base

MONEY = Numeric(18, 4, asdecimal=False)


class Location(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "locations"
    __table_args__ = (UniqueConstraint("tenant_id", "code"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), default="warehouse")
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("locations.id"), default=None)


class Sku(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "skus"
    __table_args__ = (UniqueConstraint("tenant_id", "code"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    price: Mapped[float] = mapped_column(MONEY, nullable=False)
    unit_cost: Mapped[float | None] = mapped_column(MONEY, default=None)
    category: Mapped[str | None] = mapped_column(String(128), default=None)
    unit: Mapped[str] = mapped_column(String(32), default="unit")
    leftover_value: Mapped[float] = mapped_column(MONEY, default=0.0)
    holding_cost: Mapped[float] = mapped_column(MONEY, default=0.0)
    lost_sale_penalty: Mapped[float] = mapped_column(MONEY, default=0.0)
    disposal_cost: Mapped[float] = mapped_column(MONEY, default=0.0)
    shelf_life_days: Mapped[int | None] = mapped_column(Integer, default=None)
    min_remaining_days: Mapped[int | None] = mapped_column(Integer, default=None)
    discontinued: Mapped[bool] = mapped_column(Boolean, default=False)


class Supplier(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "suppliers"
    __table_args__ = (UniqueConstraint("tenant_id", "code"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    mov: Mapped[float] = mapped_column(MONEY, default=0.0)
    fixed_fee: Mapped[float] = mapped_column(MONEY, default=0.0)
    payment_term_weeks: Mapped[int] = mapped_column(Integer, default=0)
    stated_lead_time_days: Mapped[float | None] = mapped_column(Numeric(10, 2, asdecimal=False), default=None)


class SupplierSku(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "supplier_skus"
    __table_args__ = (UniqueConstraint("tenant_id", "sku_id", "supplier_id"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    sku_id: Mapped[int] = mapped_column(ForeignKey("skus.id"), nullable=False)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), nullable=False)
    moq: Mapped[int] = mapped_column(Integer, default=0)
    case_pack: Mapped[int] = mapped_column(Integer, default=1)
    unit_cost: Mapped[float | None] = mapped_column(MONEY, default=None)
    stated_lead_time_days: Mapped[float | None] = mapped_column(Numeric(10, 2, asdecimal=False), default=None)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False)


class SupplierPriceBreak(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "supplier_price_breaks"
    __table_args__ = (UniqueConstraint("tenant_id", "supplier_sku_id", "min_qty"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    supplier_sku_id: Mapped[int] = mapped_column(ForeignKey("supplier_skus.id"), nullable=False)
    min_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_cost: Mapped[float] = mapped_column(MONEY, nullable=False)


class SupplierOrderTier(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "supplier_order_tiers"
    __table_args__ = (UniqueConstraint("tenant_id", "supplier_id", "tier"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), nullable=False)
    tier: Mapped[int] = mapped_column(Integer, nullable=False)
    min_qualifying: Mapped[float] = mapped_column(MONEY, nullable=False)
    unit_discount: Mapped[float] = mapped_column(Numeric(6, 4, asdecimal=False), default=0.0)


class CashBudget(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "cash_budgets"
    __table_args__ = (UniqueConstraint("tenant_id", "as_of"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    opening_cash: Mapped[float] = mapped_column(MONEY, nullable=False)
    min_balance: Mapped[float] = mapped_column(MONEY, default=0.0)
    horizon_weeks: Mapped[int] = mapped_column(Integer, default=8)
    inflows: Mapped[list[float]] = mapped_column(JSON, default_factory=list)
    payables: Mapped[list[float]] = mapped_column(JSON, default_factory=list)


class InventorySnapshot(Base, TenantMixin, TimestampMixin):
    __tablename__ = "inventory_snapshots"
    __table_args__ = (UniqueConstraint("tenant_id", "sku_id", "location_id", "as_of"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    sku_id: Mapped[int] = mapped_column(ForeignKey("skus.id"), nullable=False)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id"), nullable=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    on_hand: Mapped[int] = mapped_column(Integer, nullable=False)
    stockout: Mapped[bool] = mapped_column(Boolean, default=False)


class PurchaseOrder(Base, TenantMixin, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "purchase_orders"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), nullable=False)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id"), nullable=False)
    ordered_at: Mapped[date] = mapped_column(Date, nullable=False)          # required, before defaults
    status: Mapped[str] = mapped_column(String(32), default="draft")
    expected_at: Mapped[date | None] = mapped_column(Date, default=None)
    external_ref: Mapped[str | None] = mapped_column(String(128), default=None)


class PurchaseOrderLine(Base, TenantMixin, TimestampMixin):
    __tablename__ = "purchase_order_lines"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True, init=False)
    po_id: Mapped[int] = mapped_column(ForeignKey("purchase_orders.id"), nullable=False)
    sku_id: Mapped[int] = mapped_column(ForeignKey("skus.id"), nullable=False)
    qty: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_cost: Mapped[float] = mapped_column(MONEY, nullable=False)
    received_qty: Mapped[int] = mapped_column(Integer, default=0)