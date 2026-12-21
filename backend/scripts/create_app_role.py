"""Create the non-superuser application role. Run once per environment, as the owner role.

RLS is bypassed by superusers and by roles with BYPASSRLS, so the policies are inert while the
app connects as POSTGRES_USER=postgres. Migrations keep running as the owner; api/worker use this.

  $env:OWNER_DATABASE_URL="postgresql://postgres:postgres@localhost:5432/postgres"
  $env:OAAS_APP_DB_PASSWORD="<from secret store>"
  uv run python scripts/create_app_role.py
"""

import asyncio
import os
import sys

import asyncpg

ROLE = "oaas_app"


async def main() -> None:
    password = os.environ.get("OAAS_APP_DB_PASSWORD")
    if not password:
        sys.exit("OAAS_APP_DB_PASSWORD is not set; refusing to create a role without a password")
    conn = await asyncpg.connect(os.environ["OWNER_DATABASE_URL"])
    try:
        await conn.execute("SELECT set_config('oaas.app_password', $1, false)", password)
        await conn.execute(f"""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{ROLE}') THEN
                    EXECUTE format(
                        'CREATE ROLE {ROLE} LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE PASSWORD %L',
                        current_setting('oaas.app_password')
                    );
                END IF;
            END $$;
        """)
        await conn.execute("RESET oaas.app_password")
        await conn.execute(f"GRANT USAGE ON SCHEMA public TO {ROLE}")
        await conn.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {ROLE}")
        await conn.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {ROLE}")
        await conn.execute(
            f"ALTER DEFAULT PRIVILEGES IN SCHEMA public "
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {ROLE}"
        )
        await conn.execute(
            f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO {ROLE}"
        )
    finally:
        await conn.close()
    print(f"role {ROLE} ready (NOSUPERUSER, NOBYPASSRLS)")


if __name__ == "__main__":
    asyncio.run(main())