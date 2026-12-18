import uuid

import pytest

import src.modules.catalog.models  # noqa: F401  (registers tables on Base.metadata)
from src.engine.imports import CashBudgetImport, InventorySnapshotImport, SkuImport, SupplierTermsImport
from src.infrastructure.database.session import Base
from src.modules.catalog.mapping import (
    cash_budget_from_import,
    sku_from_import,
    snapshot_from_import,
    supplier_from_import,
    supplier_sku_from_import,
)

CATALOG_TABLES = {
    "locations",
    "skus",
    "suppliers",
    "supplier_skus",
    "supplier_price_breaks",
    "supplier_order_tiers",
    "cash_budgets",
    "inventory_snapshots",
    "purchase_orders",
    "purchase_order_lines",
}
TENANT = uuid.uuid4()


def test_catalog_tables_registered():
    assert CATALOG_TABLES <= set(Base.metadata.tables)


@pytest.mark.parametrize("table", sorted(CATALOG_TABLES))
def test_every_catalog_table_is_tenant_scoped(table):
    cols = Base.metadata.tables[table].columns
    assert "tenant_id" in cols and cols["tenant_id"].nullable is False
    assert any(c.name == "tenant_id" for idx in Base.metadata.tables[table].indexes for c in idx.columns)


def test_tenant_scoped_unique_keys():
    for table in ("skus", "suppliers", "supplier_skus", "cash_budgets", "inventory_snapshots"):
        uqs = [c for c in Base.metadata.tables[table].constraints if c.__class__.__name__ == "UniqueConstraint"]
        assert any("tenant_id" in [c.name for c in u.columns] for u in uqs)


def test_mapping_validates_and_sets_tenant():
    sku = sku_from_import(SkuImport("A", "L1", 10.0, unit_cost=6.0), TENANT)
    assert sku.code == "A" and sku.price == 10.0 and sku.tenant_id == TENANT
    sup = supplier_from_import(SupplierTermsImport("A", "S1"), TENANT)
    assert sup.code == "S1" and sup.tenant_id == TENANT
    link = supplier_sku_from_import(SupplierTermsImport("A", "S1", moq=12, case_pack=6), TENANT, 1, 2)
    assert link.moq == 12 and link.case_pack == 6 and link.tenant_id == TENANT
    budget = cash_budget_from_import(
        CashBudgetImport(900.0, 0.0, (0.0, 100.0), (0.0, 0.0)),
        TENANT,
        __import__("datetime").date(2026, 12, 12),
        2,
    )
    assert budget.inflows == [0.0, 100.0] and budget.tenant_id == TENANT
    snap = snapshot_from_import(InventorySnapshotImport("A", "L1", 30, "2026-12-12"), TENANT, 1, 2)
    assert snap.on_hand == 30 and snap.tenant_id == TENANT


def test_mapping_rejects_invalid_import():
    with pytest.raises(ValueError):
        sku_from_import(SkuImport("A", "L1", 0.0), TENANT)  # price must be positive
