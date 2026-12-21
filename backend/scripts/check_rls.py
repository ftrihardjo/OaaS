"""Prove tenant isolation: no tenant-scoped table without a policy, no cross-tenant reads,
and no reads at all when the tenant is unset.

  $env:OWNER_DATABASE_URL="postgresql://postgres:postgres@localhost:5432/postgres"
  $env:APP_DATABASE_URL="postgresql://oaas_app:<pw>@localhost:5432/postgres"
  uv run python scripts/check_rls.py
"""

import asyncio
import os
import sys
import uuid

import asyncpg

GAPS = """
SELECT c.relname AS name,
       c.relrowsecurity AS enabled,
       c.relforcerowsecurity AS forced,
       EXISTS (SELECT 1 FROM pg_policies p
               WHERE p.schemaname = 'public' AND p.tablename = c.relname
                 AND p.policyname = 'tenant_isolation') AS has_policy
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind = 'r'
  AND EXISTS (SELECT 1 FROM pg_attribute a
              WHERE a.attrelid = c.oid AND a.attname = 'tenant_id'
                AND a.attnum > 0 AND NOT a.attisdropped)
ORDER BY c.relname
"""


async def main() -> int:
    owner = await asyncpg.connect(os.environ["OWNER_DATABASE_URL"])
    try:
        rows = await owner.fetch(GAPS)
    finally:
        await owner.close()
    missing = [r["name"] for r in rows if not (r["enabled"] and r["forced"] and r["has_policy"])]
    if missing:
        print("tables with tenant_id but no enforced policy:", ", ".join(missing))
    else:
        print(f"all {len(rows)} tenant-scoped tables have RLS enabled, forced, and a policy")

    app = await asyncpg.connect(os.environ["APP_DATABASE_URL"])
    failures = 0
    try:
        stranger = str(uuid.uuid4())
        await app.execute("SELECT set_config('app.tenant_id', $1, false)", stranger)
        for r in rows:
            n = await app.fetchval(f'SELECT count(*) FROM "{r["name"]}"')
            if n:
                print(f"LEAK: {r['name']} returned {n} rows for an unrelated tenant")
                failures += 1
        await app.execute("RESET app.tenant_id")
        try:
            await app.fetchval(f'SELECT count(*) FROM "{rows[0]["name"]}"')
        except asyncpg.PostgresError:
            print("unset tenant fails closed")
        else:
            print("FAIL: a query succeeded with no tenant set")
            failures += 1
    finally:
        await app.close()
    return 1 if (missing or failures) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))