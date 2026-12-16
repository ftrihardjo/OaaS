import uuid
from typing import Annotated

from fastapi import Depends, Header, HTTPException
from sqlalchemy import text

from ...infrastructure.auth.deps import CurrentPrincipalDep
from ...infrastructure.dependencies import AsyncSessionDep


async def get_tenant_id(
    db: AsyncSessionDep,
    principal: CurrentPrincipalDep,
    x_tenant_id: Annotated[uuid.UUID | None, Header(alias="X-Tenant-Id")] = None,
) -> uuid.UUID:
    """Resolve the tenant and scope the DB transaction to it, or refuse.

    There is no user->tenant binding in the schema yet, so this fails closed: an account with a
    bound tenant uses it; a superuser may act for an explicit tenant during the pilot; anyone else
    gets 403 rather than another merchant's data. set_config(..., true) is transaction-local, so it
    cannot leak to the next request on a pooled connection.
    """
    bound = getattr(principal, "tenant_id", None)
    if bound is not None:
        tenant = uuid.UUID(str(bound))
    elif principal.is_superuser and x_tenant_id is not None:
        tenant = x_tenant_id
    else:
        raise HTTPException(status_code=403, detail="No tenant is bound to this account.")
    await db.execute(text("SELECT set_config('app.tenant_id', :tid, true)"), {"tid": str(tenant)})
    return tenant


TenantIdDep = Annotated[uuid.UUID, Depends(get_tenant_id)]
