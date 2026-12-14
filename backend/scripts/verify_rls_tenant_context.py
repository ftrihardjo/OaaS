"""Verify PostgreSQL tenant RLS with transaction-local ``app.tenant_id``.

Run from the backend directory after the catalog and RLS migrations are applied:

    uv run python scripts/verify_rls_tenant_context.py

The script creates temporary SKU rows inside transactions and rolls them back.
It requires a PostgreSQL runtime role that is subject to the table policies.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from src.infrastructure.config.settings import get_settings

SKU_TABLE = "skus"


@asynccontextmanager
async def transaction(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    """Yield a connection with one explicit transaction that always rolls back."""
    async with engine.connect() as connection:
        await connection.begin()
        try:
            yield connection
        finally:
            await connection.rollback()


async def set_tenant(connection: AsyncConnection, tenant_id: UUID) -> None:
    """Set the tenant only for the current transaction."""
    await connection.execute(
        text("SELECT set_config('app.tenant_id', :tenant_id, true)"),
        {"tenant_id": str(tenant_id)},
    )


async def insert_sku(connection: AsyncConnection, tenant_id: UUID, code: str) -> int:
    """Insert a minimally valid catalog SKU and return its generated id."""
    result = await connection.execute(
        text(
            """
            INSERT INTO skus (
                code, name, price, unit, leftover_value, holding_cost,
                lost_sale_penalty, disposal_cost, discontinued, tenant_id,
                created_at, is_deleted
            ) VALUES (
                :code, :name, 10.0, 'unit', 0.0, 0.0,
                0.0, 0.0, false, :tenant_id,
                CURRENT_TIMESTAMP, false
            )
            RETURNING id
            """
        ),
        {"code": code, "name": f"RLS test {code}", "tenant_id": str(tenant_id)},
    )
    return int(result.scalar_one())


async def count_visible(connection: AsyncConnection) -> int:
    result = await connection.execute(text("SELECT count(*) FROM skus"))
    return int(result.scalar_one())


async def read_code(connection: AsyncConnection, sku_id: int) -> str | None:
    result = await connection.execute(
        text("SELECT code FROM skus WHERE id = :sku_id"), {"sku_id": sku_id}
    )
    return result.scalar_one_or_none()


async def assert_policy_exists(connection: AsyncConnection) -> None:
    result = await connection.execute(
        text(
            """
            SELECT 1
            FROM pg_policies
            WHERE schemaname = current_schema()
              AND tablename = :table_name
              AND policyname = 'tenant_isolation'
            """
        ),
        {"table_name": SKU_TABLE},
    )
    if result.scalar_one_or_none() != 1:
        raise AssertionError(f"tenant_isolation policy is missing on {SKU_TABLE}")


async def verify(database_url: str) -> None:
    """Run all RLS assertions and roll back all test data."""
    engine = create_async_engine(database_url, pool_pre_ping=True)
    tenant_a = uuid4()
    tenant_b = uuid4()
    code_a = f"rls-{tenant_a.hex[:12]}"
    code_b = f"rls-{tenant_b.hex[:12]}"

    try:
        # The policy must exist before testing behavior.
        async with transaction(engine) as connection:
            await assert_policy_exists(connection)

        # Each transaction sees only its own tenant and can insert matching rows.
        async with transaction(engine) as connection_a:
            await set_tenant(connection_a, tenant_a)
            sku_a = await insert_sku(connection_a, tenant_a, code_a)
            assert await count_visible(connection_a) == 1
            assert await read_code(connection_a, sku_a) == code_a

            async with transaction(engine) as connection_b:
                await set_tenant(connection_b, tenant_b)
                assert await count_visible(connection_b) == 0
                assert await read_code(connection_b, sku_a) is None
                sku_b = await insert_sku(connection_b, tenant_b, code_b)
                assert await count_visible(connection_b) == 1

                # UPDATE is silently scoped to visible rows; tenant B cannot alter A.
                update = await connection_b.execute(
                    text("UPDATE skus SET name = 'cross-tenant-write' WHERE id = :sku_id"),
                    {"sku_id": sku_a},
                )
                assert update.rowcount == 0

                # WITH CHECK must reject an insert carrying another tenant id.
                try:
                    async with connection_b.begin_nested():
                        await insert_sku(connection_b, tenant_a, f"bad-{tenant_b.hex[:12]}")
                except DBAPIError:
                    pass
                else:
                    raise AssertionError("cross-tenant insert was not rejected by RLS")

                assert await read_code(connection_b, sku_b) == code_b

            # Tenant A can still see its own row after tenant B's transaction ends.
            assert await count_visible(connection_a) == 1
            assert await read_code(connection_a, sku_a) == code_a

        # Transaction-local configuration must not leak through the pool.
        async with transaction(engine) as connection_without_context:
            setting = await connection_without_context.execute(
                text("SELECT current_setting('app.tenant_id', true)")
            )
            setting_value = setting.scalar_one_or_none()
            assert setting_value in (None, ""), (
                f"tenant context leaked through the pool: {setting_value!r}"
            )
            try:
                await count_visible(connection_without_context)
            except DBAPIError:
                pass
            else:
                raise AssertionError("query without app.tenant_id was not rejected")

    finally:
        await engine.dispose()


async def main() -> int:
    database_url = os.getenv("DATABASE_URL") or get_settings().DATABASE_URL
    try:
        await verify(database_url)
    except Exception as exc:  # pragma: no cover - CLI failure path
        print(f"RLS verification failed: {exc}", file=sys.stderr)
        return 1

    print("RLS tenant-context verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
