"""Phase 0: the engine must stay independent of FastAPI, SQLAlchemy, Redis and provider SDKs."""

import ast
from pathlib import Path

FORBIDDEN = {
    "fastapi",
    "starlette",
    "sqlalchemy",
    "sqlmodel",
    "redis",
    "taskiq",
    "pydantic",
    "httpx",
    "alembic",
    "fastcrud",
    "crudauth",
    "aiomcache",
    "asyncpg",
    "sqladmin",
}
ENGINE = Path(__file__).resolve().parents[3] / "src" / "engine"


def test_engine_imports_no_framework_or_io():
    offenders = []
    for py in ENGINE.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            else:
                continue  # relative imports are internal to the engine
            for root in roots:
                if root in FORBIDDEN:
                    offenders.append(f"{py.name}:{node.lineno} imports {root}")
    assert not offenders, "engine must stay pure:\n" + "\n".join(offenders)
