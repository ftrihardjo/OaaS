from uuid import uuid4

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.asyncio


SKU_CSV = """sku,location,price,unit_cost\nSKU-1,WH-1,12.50,7.00\nSKU-BAD,WH-1,not-a-number,7.00\n"""


async def test_import_persists_accepted_rows_and_rejected_rows(
    superuser_auth_client: AsyncClient,
) -> None:
    tenant_id = uuid4()

    response = await superuser_auth_client.post(
        "/api/v1/imports/skus",
        headers={"X-Tenant-Id": str(tenant_id)},
        content=SKU_CSV,
    )

    assert response.status_code == 201
    run = response.json()
    assert run["accepted_count"] == 1
    assert run["rejected_count"] == 1
    assert run["status"] == "accepted_with_rejections"

    rejected = await superuser_auth_client.get(
        f"/api/v1/imports/{run['id']}/rejected",
        headers={"X-Tenant-Id": str(tenant_id)},
    )
    assert rejected.status_code == 200
    assert len(rejected.json()) == 1
    assert rejected.json()[0]["line"] == 3
    assert rejected.json()[0]["raw_row"]["sku"] == "SKU-BAD"


async def test_repeating_the_same_source_is_idempotent(superuser_auth_client: AsyncClient) -> None:
    tenant_id = uuid4()
    headers = {"X-Tenant-Id": str(tenant_id)}

    first = await superuser_auth_client.post("/api/v1/imports/locations", headers=headers, content="code,name\nWH-1,Main\n")
    second = await superuser_auth_client.post("/api/v1/imports/locations", headers=headers, content="code,name\nWH-1,Main\n")

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json()["id"] == first.json()["id"]


async def test_import_requires_tenant_context(superuser_auth_client: AsyncClient) -> None:
    response = await superuser_auth_client.post(
        "/api/v1/imports/locations",
        content="code,name\nWH-1,Main\n",
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "No tenant is bound to this account."


async def test_unsupported_import_kind_returns_structured_staging_error(
    superuser_auth_client: AsyncClient,
) -> None:
    response = await superuser_auth_client.post(
        "/api/v1/imports/not-a-dataset",
        headers={"X-Tenant-Id": str(uuid4())},
        content="code,name\nWH-1,Main\n",
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "unsupported_import_kind"
    assert detail["kind"] == "not-a-dataset"
    assert "locations" in detail["supported_kinds"]


async def test_rejected_rows_support_filters_and_tenant_wide_query(
    superuser_auth_client: AsyncClient,
) -> None:
    tenant_id = uuid4()
    headers = {"X-Tenant-Id": str(tenant_id)}
    created = await superuser_auth_client.post("/api/v1/imports/skus", headers=headers, content=SKU_CSV)
    run_id = created.json()["id"]

    filtered = await superuser_auth_client.get(
        f"/api/v1/imports/{run_id}/rejected",
        headers=headers,
        params={"message_contains": "could not convert", "has_raw_row": "true", "line_min": 3},
    )
    tenant_wide = await superuser_auth_client.get(
        "/api/v1/imports/rejected",
        headers=headers,
        params={"kind": "skus", "message_contains": "could not convert"},
    )

    assert filtered.status_code == 200
    assert len(filtered.json()) == 1
    assert tenant_wide.status_code == 200
    assert [row["import_run_id"] for row in tenant_wide.json()] == [run_id]


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/api/v1/imports/rejected", {"line_min": 5, "line_max": 2}),
        ("/api/v1/imports/rejected", {"kind": "not-a-dataset"}),
    ],
)
async def test_rejected_query_rejects_invalid_filter_values(
    superuser_auth_client: AsyncClient,
    path: str,
    params: dict[str, object],
) -> None:
    response = await superuser_auth_client.get(
        path,
        headers={"X-Tenant-Id": str(uuid4())},
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "query",
    [
        {"limit": 0},
        {"limit": 201},
        {"offset": -1},
        {"line_min": 0},
        {"line_max": 0},
        {"message_contains": ""},
    ],
)
async def test_rejected_query_enforces_filter_bounds(
    superuser_auth_client: AsyncClient,
    query: dict[str, object],
) -> None:
    response = await superuser_auth_client.get(
        "/api/v1/imports/rejected",
        headers={"X-Tenant-Id": str(uuid4())},
        params=query,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("run_id", ["0", "2147483648"])
async def test_rejected_run_path_enforces_integer_bounds(
    superuser_auth_client: AsyncClient,
    run_id: str,
) -> None:
    response = await superuser_auth_client.get(
        f"/api/v1/imports/{run_id}/rejected",
        headers={"X-Tenant-Id": str(uuid4())},
    )

    assert response.status_code == 422


async def test_apply_run_path_enforces_integer_bounds(superuser_auth_client: AsyncClient) -> None:
    response = await superuser_auth_client.post(
        "/api/v1/imports/0/apply",
        headers={"X-Tenant-Id": str(uuid4())},
    )

    assert response.status_code == 422


async def test_import_runs_are_isolated_by_tenant(superuser_auth_client: AsyncClient) -> None:
    owner_tenant = uuid4()
    other_tenant = uuid4()
    owner_headers = {"X-Tenant-Id": str(owner_tenant)}
    other_headers = {"X-Tenant-Id": str(other_tenant)}

    created = await superuser_auth_client.post(
        "/api/v1/imports/locations",
        headers=owner_headers,
        content="code,name\nWH-1,Main\n",
    )
    run_id = created.json()["id"]

    listing = await superuser_auth_client.get("/api/v1/imports", headers=other_headers)
    rejected = await superuser_auth_client.get(f"/api/v1/imports/{run_id}/rejected", headers=other_headers)
    apply = await superuser_auth_client.post(f"/api/v1/imports/{run_id}/apply", headers=other_headers)

    assert listing.status_code == 200
    assert listing.json() == []
    assert rejected.status_code == 404
    assert apply.status_code == 404
