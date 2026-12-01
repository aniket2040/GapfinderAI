"""Authentication endpoints: register, login, refresh, logout.

Mounted under ``/api/auth`` by ``backend.main``.

Security notes:
* Login returns the same 401 for an unknown email and a wrong password, and
  runs a bcrypt check in both cases so response time does not reveal which.
* Self-registration can create ``student`` or ``teacher`` accounts only.
* Refresh tokens are single use: each refresh revokes the token it consumed.
* Logout revokes the presented access token and, if supplied, the refresh
  token. Revoked ids are kept until the tokens expire.
* Passwords and tokens are never logged.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Response, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.dependencies import get_token_payload, service_unavailable
from backend.core.logging import get_logger
from backend.core.metrics import record_event
from backend.core.sanitization import sanitize_text
from backend.database.base import get_db_session
from backend.models.audit import AuditLogType
from backend.models.user import User, UserRole
from backend.services.audit_service import audit_annotate, audit_log
from backend.services.auth_service import (
    BCRYPT_MAX_PASSWORD_BYTES,
    REFRESH_TOKEN_TYPE,
    AuthService,
    InvalidTokenError,
    TokenPayload,
    UserNotFoundError,
    get_auth_service,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from backend.services.token_revocation import (
    RevocationStoreError,
    TokenRevocationStore,
    get_token_revocation_store,
)
from backend.services.user_repository import (
    DuplicateEmailError,
    UserRepository,
    get_user_repository,
    normalize_email,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

MIN_PASSWORD_LENGTH = 8
MAX_FULL_NAME_LENGTH = 255
_LOGIN_FAILED_DETAIL = "Incorrect email or password"
_INVALID_REFRESH_DETAIL = "Invalid or expired refresh token"
_EMAIL_TAKEN_DETAIL = "Email already registered"


# --------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------- #
def _check_password_bytes(value: str) -> str:
    if len(value.encode("utf-8")) > BCRYPT_MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password must be at most {BCRYPT_MAX_PASSWORD_BYTES} bytes when UTF-8 encoded"
        )
    return value


class RegisterRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "email": "ada@example.com",
                    "password": "correct horse battery",
                    "full_name": "Ada Lovelace",
                    "role": "student",
                }
            ]
        },
    )

    email: EmailStr = Field(max_length=255, description="Stored in lower case; must be unique.")
    password: str = Field(
        min_length=MIN_PASSWORD_LENGTH,
        description=(
            f"At least {MIN_PASSWORD_LENGTH} characters and at most "
            f"{BCRYPT_MAX_PASSWORD_BYTES} bytes when UTF-8 encoded."
        ),
    )
    full_name: str = Field(min_length=1, max_length=MAX_FULL_NAME_LENGTH)
    # Admin accounts cannot be self-registered.
    role: Literal[UserRole.STUDENT, UserRole.TEACHER] = Field(
        default=UserRole.STUDENT,
        description="`student` or `teacher`. Admin accounts cannot be self-registered.",
    )

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, value: str) -> str:
        return normalize_email(value)

    @field_validator("password")
    @classmethod
    def _password_bytes(cls, value: str) -> str:
        return _check_password_bytes(value)

    @field_validator("full_name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        # Strips control characters and HTML-escapes the name (XSS).
        value = sanitize_text(value, max_length=MAX_FULL_NAME_LENGTH)
        if not value:
            raise ValueError("Full name must not be blank")
        return value


class LoginRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"email": "ada@example.com", "password": "correct horse battery"}]
        },
    )

    # Plain str (not EmailStr): a malformed email is just a failed login, and
    # we do not want a different status code to hint at account formats.
    email: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=1024)


class RefreshRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"refresh_token": "<refresh_token>"}]},
    )

    refresh_token: str = Field(min_length=1, max_length=4096)


class LogoutRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"refresh_token": "<refresh_token>"}]},
    )

    refresh_token: Optional[str] = Field(
        default=None, max_length=4096, description="Also revoke this refresh token."
    )


class UserResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "examples": [
                {
                    "id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
                    "email": "ada@example.com",
                    "full_name": "Ada Lovelace",
                    "role": "student",
                    "created_at": "2025-05-01T09:30:00Z",
                }
            ]
        },
    )

    id: uuid.UUID
    email: str
    full_name: str
    role: UserRole
    created_at: Optional[datetime] = None


class TokenResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "access_token": "<jwt access token>",
                    "refresh_token": "<jwt refresh token>",
                    "token_type": "bearer",
                    "expires_in": 1800,
                }
            ]
        }
    )

    access_token: str = Field(description="Send as `Authorization: Bearer <access_token>`.")
    refresh_token: str = Field(description="Single use; exchange at `/api/auth/refresh`.")
    token_type: str = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds")


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """Hash checked when the email is unknown, to equalize login timing."""
    return hash_password(uuid.uuid4().hex)


def _token_response(auth_service: AuthService, user: User) -> TokenResponse:
    pair = auth_service.create_token_pair(user)
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        token_type=pair.token_type,
        expires_in=pair.expires_in,
    )


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


# --------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------- #
@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"description": "Email already registered"}},
)
@audit_log(
    AuditLogType.USER_ACTION,
    "user_registered",
    component="auth",
    resource_type="user",
    resource_id=lambda arguments, result: result.id,
    user_id=lambda arguments, result: result.id,
    include=("body",),
    output=lambda result: {"user_id": result.id, "role": result.role},
)
async def register(
    body: RegisterRequest,
    users: UserRepository = Depends(get_user_repository),
) -> User:
    """Create a student or teacher account."""
    if await users.get_by_email(body.email) is not None:
        record_event("user_registrations", "conflict")
        raise HTTPException(status.HTTP_409_CONFLICT, detail=_EMAIL_TAKEN_DETAIL)

    password_hash = await run_in_threadpool(hash_password, body.password)
    user = User(
        id=uuid.uuid4(),
        email=body.email,
        password_hash=password_hash,
        full_name=body.full_name,
        role=UserRole(body.role),
        metadata_={},
    )
    try:
        user = await users.create(user)
    except DuplicateEmailError:
        # Lost a race with a concurrent registration for the same email.
        record_event("user_registrations", "conflict")
        raise HTTPException(status.HTTP_409_CONFLICT, detail=_EMAIL_TAKEN_DETAIL) from None

    record_event("user_registrations", "success")
    logger.info("Registered user %s with role %s", user.id, user.role.value)
    return user


@router.post(
    "/login",
    response_model=TokenResponse,
    responses={401: {"description": "Incorrect email or password"}},
)
@audit_log(
    AuditLogType.USER_LOGIN,
    "user_login",
    component="auth",
    include=("body",),
    capture_output=False,  # the result holds the issued tokens
)
async def login(
    body: LoginRequest,
    users: UserRepository = Depends(get_user_repository),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Exchange email and password for an access + refresh token pair."""
    user = await users.get_by_email(body.email)
    stored_hash = user.password_hash if user is not None else _dummy_password_hash()
    password_ok = await run_in_threadpool(verify_password, body.password, stored_hash)

    if user is None or not password_ok:
        logger.info("Failed login attempt")
        record_event("user_logins", "failure")
        raise _unauthorized(_LOGIN_FAILED_DETAIL)

    if password_needs_rehash(user.password_hash):
        user.password_hash = await run_in_threadpool(hash_password, body.password)
    user.last_login = datetime.now(timezone.utc)
    await users.save(user)

    record_event("user_logins", "success")
    logger.info("User %s logged in", user.id)
    audit_annotate(user_id=user.id, resource_type="user", resource_id=user.id)
    return _token_response(auth_service, user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    responses={401: {"description": "Invalid, expired or already used refresh token"}},
)
async def refresh(
    body: RefreshRequest,
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
) -> TokenResponse:
    """Exchange a refresh token for a new token pair. The old refresh token is revoked."""
    try:
        pair = await auth_service.refresh_tokens(session, body.refresh_token, revocation_store)
    except (InvalidTokenError, UserNotFoundError) as exc:
        logger.info("Rejected refresh token: %s", exc)
        raise _unauthorized(_INVALID_REFRESH_DETAIL) from None
    except RevocationStoreError:
        logger.error("Token revocation store unavailable during refresh")
        raise service_unavailable() from None

    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        token_type=pair.token_type,
        expires_in=pair.expires_in,
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
@audit_log(
    AuditLogType.USER_ACTION,
    "user_logout",
    component="auth",
    user_id="access.user_id",
    include=(),  # the body and token claims are credentials
    capture_output=False,
)
async def logout(
    body: Optional[LogoutRequest] = Body(default=None),
    access: TokenPayload = Depends(get_token_payload),
    auth_service: AuthService = Depends(get_auth_service),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
) -> Response:
    """Revoke the current access token and, if given, the refresh token.

    An invalid, expired or foreign refresh token in the body is ignored: it is
    already unusable or not the caller's to revoke, and the access token is
    still revoked.
    """
    try:
        await revocation_store.revoke(access.jti, access.expires_at)

        if body is not None and body.refresh_token:
            try:
                refresh_payload = auth_service.verify_token(body.refresh_token, REFRESH_TOKEN_TYPE)
            except InvalidTokenError:
                refresh_payload = None
            if refresh_payload is not None and refresh_payload.user_id == access.user_id:
                await revocation_store.revoke(refresh_payload.jti, refresh_payload.expires_at)
            else:
                logger.info("Logout for user %s ignored an unusable refresh token", access.user_id)
    except RevocationStoreError:
        logger.error("Token revocation store unavailable during logout")
        raise service_unavailable() from None

    logger.info("User %s logged out", access.user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
