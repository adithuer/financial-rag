"""The bearer token every route but /health requires: API_KEY.

All users share it, so it can't tell them apart.
"""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_bearer = HTTPBearer(auto_error=False)


async def require_api_key(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """401 unless the request carries API_KEY as its bearer token."""
    key = request.app.state.settings.api_key
    if (
        credentials is None
        or key is None
        or not key.get_secret_value()
        or not secrets.compare_digest(
            credentials.credentials.encode(), key.get_secret_value().encode()
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or wrong API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
