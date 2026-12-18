"""Map validated engine import contracts to catalog ORM rows (no DB access here)."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from .models import CashBudget, InventorySnapshot, Sku, Supplier, SupplierSku

if TYPE_CHECKING:
    import uuid as uuid_pkg

    from ...engine.imports import CashBudgetImport, InventorySnapshotImport, SkuImport, SupplierTermsImport


def sku_from_import(row: SkuImport, tenant_id: uuid_pkg.UUID) -> Sku:
    row.validate()
    sku = Sku(
        code=row.sku,
        name=row.sku,
        price=row.price,
        unit_cost=row.unit_cost,
        leftover_value=row.leftover_value,
        holding_cost=row.holding_cost,
        lost_sale_penalty=row.lost_sale_penalty,
        disposal_cost=row.disposal_cost,
        discontinued=row.discontinued,
    )
    sku.tenant_id = tenant_id
    return sku


def supplier_from_import(row: SupplierTermsImport, tenant_id: uuid_pkg.UUID) -> Supplier:
    row.validate()
    sup = Supplier(code=row.supplier, name=row.supplier, payment_term_weeks=row.payment_term_weeks)
    sup.tenant_id = tenant_id
    return sup


def supplier_sku_from_import(row: SupplierTermsImport, tenant_id: uuid_pkg.UUID, sku_id: int, supplier_id: int) -> SupplierSku:
    row.validate()
    link = SupplierSku(
        sku_id=sku_id,
        supplier_id=supplier_id,
        moq=row.moq,
        case_pack=row.case_pack,
        unit_cost=row.unit_cost,
        stated_lead_time_days=row.stated_lead_time_days,
    )
    link.tenant_id = tenant_id
    return link


def cash_budget_from_import(row: CashBudgetImport, tenant_id: uuid_pkg.UUID, as_of: date, horizon_weeks: int) -> CashBudget:
    row.validate()
    budget = CashBudget(
        as_of=as_of,
        opening_cash=row.opening_cash,
        min_balance=row.min_balance,
        horizon_weeks=horizon_weeks,
        inflows=list(row.inflows),
        payables=list(row.payables),
    )
    budget.tenant_id = tenant_id
    return budget


def snapshot_from_import(
    row: InventorySnapshotImport, tenant_id: uuid_pkg.UUID, sku_id: int, location_id: int
) -> InventorySnapshot:
    row.validate()
    snap = InventorySnapshot(
        sku_id=sku_id,
        location_id=location_id,
        as_of=date.fromisoformat(row.as_of),
        on_hand=row.on_hand,
        stockout=row.stockout,
    )
    snap.tenant_id = tenant_id
    return snap
