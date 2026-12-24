"""rls: every tenant-scoped table, discovered from the live schema

Tables created by metadata.create_all (CREATE_TABLES_ON_STARTUP) carry no policies, and an
edited migration that was already applied never re-runs. Discovering the set at upgrade time
covering both, and cannot drift when a new tenant table lands.

Revision ID: rls_all_tenant_tables
Revises: 7f4a9c1e2b30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "rls_all_tenant_tables"
down_revision: str | Sequence[str] | None = "7f4a9c1e2b30"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

POLICY = "tenant_isolation"
USING = "tenant_id = current_setting('app.tenant_id')::uuid"


def _tenant_tables(conn) -> list[str]:
    insp = sa.inspect(conn)
    return sorted(
        name
        for name in insp.get_table_names(schema="public")
        if "tenant_id" in {c["name"] for c in insp.get_columns(name, schema="public")}
    )


def upgrade() -> None:
    conn = op.get_bind()
    quote = conn.dialect.identifier_preparer.quote
    for table in _tenant_tables(conn):
        t = quote(table)
        op.execute(sa.text(f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY"))
        op.execute(sa.text(f"ALTER TABLE {t} FORCE ROW LEVEL SECURITY"))
        op.execute(sa.text(f"DROP POLICY IF EXISTS {POLICY} ON {t}"))
        op.execute(sa.text(f"CREATE POLICY {POLICY} ON {t} USING ({USING}) WITH CHECK ({USING})"))


def downgrade() -> None:
    conn = op.get_bind()
    quote = conn.dialect.identifier_preparer.quote
    for table in _tenant_tables(conn):
        t = quote(table)
        op.execute(sa.text(f"DROP POLICY IF EXISTS {POLICY} ON {t}"))
        op.execute(sa.text(f"ALTER TABLE {t} DISABLE ROW LEVEL SECURITY"))
