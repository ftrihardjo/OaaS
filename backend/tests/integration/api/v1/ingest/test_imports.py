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
