"""FastAPI authentication and authorization dependencies.

``get_current_user`` resolves the bearer token to a ``User`` and maps every
auth failure to a generic 401 so clients learn nothing about why a token was
rejected. ``require_permission`` wraps an endpoint and returns 403 when the
user's role lacks a permission.

Token checks live in ``get_token_payload``, including the revocation lookup
on ``payload.jti`` (logout), so endpoints depending on ``get_current_user``
get it automatically.
"""

from __future__ import annotations

import inspect
from functools import wraps
from typing import Any, Awaitable, Callable, Optional, TypeVar

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.logging import get_logger
from backend.core.permissions import Permission, has_permission
from backend.database.base import get_db_session
from backend.models.user import User
from backend.services.auth_service import (
    ACCESS_TOKEN_TYPE,
    AuthService,
    InvalidTokenError,
    TokenPayload,
    get_auth_service,
)
from backend.services.token_revocation import (
    RevocationStoreError,
    TokenRevocationStore,
    get_token_revocation_store,
)

logger = get_logger(__name__)

# auto_error=False: FastAPI's default returns 403 for a missing header; a
# missing credential is an authentication failure and must be 401.
bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    bearerFormat="JWT",
    description=(
        "JWT access token from `POST /api/auth/login` or `POST /api/auth/refresh`. "
        "Send it as `Authorization: Bearer <access_token>`."
    ),
)

_UNAUTHORIZED_DETAIL = "Could not validate credentials"
_FORBIDDEN_DETAIL = "Insufficient permissions"

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


def service_unavailable() -> HTTPException:
    """503 returned when an auth backing service (revocation store) is down."""
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Authentication service temporarily unavailable",
    )


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=_UNAUTHORIZED_DETAIL,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_token_payload(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    auth_service: AuthService = Depends(get_auth_service),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
) -> TokenPayload:
    """Verify the bearer access token and return its claims.

    Raises:
        HTTPException(401): if the header is missing, the token is invalid,
            or the token has been revoked (logout).
        HTTPException(503): if the revocation store is unavailable.
    """
    if credentials is None or not credentials.credentials:
        raise _unauthorized()
    try:
        payload = auth_service.verify_token(credentials.credentials, ACCESS_TOKEN_TYPE)
    except InvalidTokenError as exc:
        logger.info("Rejected access token: %s", exc)
        raise _unauthorized() from None

    try:
        revoked = await revocation_store.is_revoked(payload.jti)
    except RevocationStoreError:
        # Fail closed: without the store we cannot tell if the token was revoked.
        logger.error("Token revocation store unavailable")
        raise service_unavailable() from None
    if revoked:
        logger.info("Rejected revoked access token for user %s", payload.user_id)
        raise _unauthorized()
    return payload


async def get_current_user(
    payload: TokenPayload = Depends(get_token_payload),
    session: AsyncSession = Depends(get_db_session),
) -> User:
    """Return the authenticated user for the request.

    Raises:
        HTTPException(401): if the token is invalid or the user no longer exists.
    """
    user = await session.get(User, payload.user_id)
    if user is None:
        logger.info("Access token refers to a missing user")
        raise _unauthorized()
    return user


def require_permission(*permissions: Permission) -> Callable[[F], F]:
    """Decorate an async endpoint so it requires all given permissions.

    The endpoint must declare ``current_user: User = Depends(get_current_user)``.
    Permissions are checked against the user's current role from the database,
    not the role claim in the token, so role changes apply immediately.

    Usage::

        @router.get("/classes/{class_id}/analytics")
        @require_permission(Permission.READ_CLASS_ANALYTICS)
        async def class_analytics(class_id: UUID,
                                  current_user: User = Depends(get_current_user)):
            ...

    Raises (at request time):
        HTTPException(401): if no authenticated user was injected.
        HTTPException(403): if the user's role lacks any required permission.
    """
    if not permissions:
        raise ValueError("require_permission needs at least one permission")
    required = tuple(Permission(p) for p in permissions)

    def decorator(func: F) -> F:
        if not inspect.iscoroutinefunction(func):
            raise TypeError("require_permission can only decorate async functions")
        if "current_user" not in inspect.signature(func).parameters:
            raise TypeError(
                f"{func.__name__} must declare a 'current_user' parameter "
                "(Depends(get_current_user)) to use require_permission"
            )

        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            current_user = kwargs.get("current_user")
            if not isinstance(current_user, User):
                raise _unauthorized()
            missing = [p for p in required if not has_permission(current_user.role, p)]
            if missing:
                logger.info(
                    "Permission denied for user %s: missing %s",
                    current_user.id,
                    [p.value for p in missing],
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=_FORBIDDEN_DETAIL,
                )
            return await func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
