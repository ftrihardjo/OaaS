"""Row-level security must isolate tenants once the app runs as a non-superuser.

The migrations enable and force RLS with a ``tenant_isolation`` policy on every
tenant-scoped table, but the policies are inert while the app connects as a
superuser (superusers bypass RLS even with FORCE). This test mirrors the
migration DDL on one tenant table, provisions the NOSUPERUSER NOBYPASSRLS login
that ``scripts/create_app_role.py`` creates, and proves the two guarantees the
scripts claim: no cross-tenant rows are readable, and a read with no tenant set
fails closed rather than returning everything.
"""

from __future__ import annotations

import uuid

import asyncpg
import pytest

pytestmark = pytest.mark.asyncio

ROLE = "oaas_app"
ROLE_PASSWORD = "role-password-for-tests"

POLICY_STATEMENTS = (
    "ALTER TABLE skus ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE skus FORCE ROW LEVEL SECURITY",
    "CREATE POLICY tenant_isolation ON skus "
    "USING (tenant_id = current_setting('app.tenant_id')::uuid) "
    "WITH CHECK (tenant_id = current_setting('app.tenant_id')::uuid)",
)


def _owner_url(test_db_url: str) -> str:
    return test_db_url.replace("postgresql+asyncpg://", "postgresql://", 1)


def _role_url(test_db_url: str) -> str:
    host = test_db_url.split("@", 1)[1]
    return f"postgresql://{ROLE}:{ROLE_PASSWORD}@{host}"


async def _drop_leftovers(owner: asyncpg.Connection) -> None:
    """Drop what an earlier run left behind.

    GRANT USAGE ON SCHEMA public leaves a dependency the role cannot be dropped
    with, so the grant is revoked first; a table's own grants die with it.
    """
    await owner.execute("DROP POLICY IF EXISTS tenant_isolation ON skus")
    await owner.execute("DROP TABLE IF EXISTS skus")
    if await owner.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", ROLE):
        await owner.execute(f"REVOKE USAGE ON SCHEMA public FROM {ROLE}")
    await owner.execute(f"DROP ROLE IF EXISTS {ROLE}")


async def test_the_app_role_reads_only_its_own_tenant_and_fails_closed(test_db_url: str):
    owner = await asyncpg.connect(_owner_url(test_db_url))
    try:
        await _drop_leftovers(owner)
        await owner.execute("CREATE TABLE skus (id integer PRIMARY KEY, code text NOT NULL, tenant_id uuid NOT NULL)")
        for statement in POLICY_STATEMENTS:
            await owner.execute(statement)
        await owner.execute(f"CREATE ROLE {ROLE} LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD '{ROLE_PASSWORD}'")
        await owner.execute(f"GRANT USAGE ON SCHEMA public TO {ROLE}")
        await owner.execute(f"GRANT SELECT ON skus TO {ROLE}")

        tenant_a, tenant_b = uuid.uuid4(), uuid.uuid4()
        # The owner (superuser) writes both tenants' rows; RLS never applies to it.
        await owner.execute("INSERT INTO skus VALUES (1, $1, $2)", "A-SKU", tenant_a)
        await owner.execute("INSERT INTO skus VALUES (2, $1, $2)", "B-SKU", tenant_b)
    finally:
        await owner.close()

    app = await asyncpg.connect(_role_url(test_db_url))
    try:
        await app.execute("SELECT set_config('app.tenant_id', $1, false)", str(tenant_a))
        visible = await app.fetch("SELECT id, code FROM skus")
        assert [(row["id"], row["code"]) for row in visible] == [(1, "A-SKU")]

        await app.execute("SELECT set_config('app.tenant_id', $1, false)", str(tenant_b))
        visible = await app.fetch("SELECT id, code FROM skus")
        assert [(row["id"], row["code"]) for row in visible] == [(2, "B-SKU")]

        # With no tenant set the policy must fail closed, not return every row.
        # RESET leaves the custom GUC defined with an empty value, so the uuid
        # cast inside the policy is what fails; a session that never set it
        # fails on the missing parameter instead. Both close the door.
        await app.execute("RESET app.tenant_id")
        with pytest.raises(asyncpg.PostgresError, match="type uuid|configuration parameter"):
            await app.fetch("SELECT count(*) FROM skus")
    finally:
        await app.close()

    owner = await asyncpg.connect(_owner_url(test_db_url))
    try:
        await _drop_leftovers(owner)
    finally:
        await owner.close()
