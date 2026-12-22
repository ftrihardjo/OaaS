"""Every tenant-scoped table must be covered by a row-level-security policy.

Each RLS migration carries a table tuple and loops over it. A new feature that adds a
tenant table without adding it to that loop would ship without isolation, so this
compares the ORM's tenant tables against the union the migrations declare. No database
is needed; the isolation behaviour itself is proved by tests/integration/test_rls_isolation.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from src.infrastructure.database.registry import import_models
from src.infrastructure.database.session import Base

VERSIONS = Path(__file__).resolve().parents[3] / "migrations" / "versions"


def _declared_policy_tables() -> set[str]:
    covered: set[str] = set()
    for path in sorted(VERSIONS.glob("*.py")):
        spec = importlib.util.spec_from_file_location(f"_rls_migration_{path.stem}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in ("TABLES", "TENANT_TABLES"):
            covered.update(getattr(module, name, ()))
    return covered


def test_every_tenant_table_is_covered_by_an_rls_policy():
    import_models()
    tenant_tables = {name for name, table in Base.metadata.tables.items() if "tenant_id" in table.columns}
    assert tenant_tables, "no tenant-scoped tables were discovered"
    missing = tenant_tables - _declared_policy_tables()
    assert not missing, f"tenant tables with no RLS policy in any migration: {sorted(missing)}"
