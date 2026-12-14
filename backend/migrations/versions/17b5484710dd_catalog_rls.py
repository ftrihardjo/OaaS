"""catalog: tenant row-level security

Revision ID: catalog_rls
Revises: 17b5484710dd
"""
from alembic import op

TABLES = [
    "locations", "skus", "suppliers", "supplier_skus", "supplier_price_breaks",
    "supplier_order_tiers", "cash_budgets", "inventory_snapshots",
    "purchase_orders", "purchase_order_lines",
]

def upgrade() -> None:
    for t in TABLES:
        op.execute(f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {t} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {t} "
            f"USING (tenant_id = current_setting('app.tenant_id')::uuid) "
            f"WITH CHECK (tenant_id = current_setting('app.tenant_id')::uuid)"
        )

def downgrade() -> None:
    for t in TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {t}")
        op.execute(f"ALTER TABLE {t} DISABLE ROW LEVEL SECURITY")