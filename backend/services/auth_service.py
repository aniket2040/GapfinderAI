"""Authentication service: password hashing and JWT token handling.

Passwords are hashed with bcrypt via passlib. Tokens are signed JWTs
(python-jose) of two kinds:

* ``access`` tokens: short-lived, carry the user id and role.
* ``refresh`` tokens: long-lived, used only to obtain a new token pair.

Every token carries a unique ``jti`` so individual tokens can be revoked
later (logout, task 4.3). This module raises domain exceptions rather than
``HTTPException``; the FastAPI dependency layer (task 4.2) maps them to 401.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Optional

from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.models.user import User, UserRole

if TYPE_CHECKING:
    from backend.services.token_revocation import TokenRevocationStore

logger = get_logger(__name__)

ACCESS_TOKEN_TYPE = "access"
REFRESH_TOKEN_TYPE = "refresh"

# bcrypt only uses the first 72 bytes of a password. Longer inputs are
# rejected so two different passwords can never share a hash.
BCRYPT_MAX_PASSWORD_BYTES = 72

_DEFAULT_SECRET_PLACEHOLDER = "your-secret-key-change-in-production"

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


class AuthError(Exception):
    """Base class for authentication failures."""


class InvalidTokenError(AuthError):
    """Token is malformed, expired, has a bad signature or the wrong type."""


class UserNotFoundError(AuthError):
    """Token is valid but the user it refers to no longer exists."""


@dataclass(frozen=True)
class TokenPayload:
    """Decoded and validated token claims."""

    user_id: uuid.UUID
    token_type: str
    jti: str
    issued_at: datetime
    expires_at: datetime
    role: Optional[UserRole] = None


@dataclass(frozen=True)
class TokenPair:
    """Access and refresh token issued together."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 0  # access token lifetime in seconds


def _password_too_long(password: str) -> bool:
    return len(password.encode("utf-8")) > BCRYPT_MAX_PASSWORD_BYTES


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt.

    Raises:
        ValueError: if the password is empty or longer than 72 UTF-8 bytes.
    """
    if not password:
        raise ValueError("Password must not be empty")
    if _password_too_long(password):
        raise ValueError(
            f"Password must be at most {BCRYPT_MAX_PASSWORD_BYTES} bytes"
        )
    return pwd_context.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Return True if ``plain_password`` matches ``password_hash``.

    Never raises for bad input; malformed hashes or oversize passwords
    simply fail verification.
    """
    if not plain_password or not password_hash or _password_too_long(plain_password):
        return False
    try:
        return pwd_context.verify(plain_password, password_hash)
    except (ValueError, TypeError):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    """Return True if the hash uses outdated parameters and should be redone."""
    return pwd_context.needs_update(password_hash)


class AuthService:
    """Issues, verifies and refreshes JWT tokens."""

    def __init__(
        self,
        secret_key: str,
        algorithm: str = "HS256",
        access_token_expire_minutes: int = 30,
        refresh_token_expire_days: int = 7,
    ) -> None:
        if not secret_key:
            raise ValueError("JWT secret key must be configured")
        if secret_key == _DEFAULT_SECRET_PLACEHOLDER:
            logger.warning(
                "Using the default placeholder JWT secret; set SECRET_KEY in the environment"
            )
        self.secret_key = secret_key
        self.algorithm = algorithm
        self.access_token_expire = timedelta(minutes=access_token_expire_minutes)
        self.refresh_token_expire = timedelta(days=refresh_token_expire_days)

    @classmethod
    def from_settings(cls) -> "AuthService":
        """Build an AuthService from application settings."""
        return cls(
            secret_key=settings.SECRET_KEY,
            algorithm=settings.ALGORITHM,
            access_token_expire_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
            refresh_token_expire_days=settings.REFRESH_TOKEN_EXPIRE_DAYS,
        )

    # ------------------------------------------------------------------ #
    # Token creation
    # ------------------------------------------------------------------ #
    def _encode(
        self,
        user_id: uuid.UUID | str,
        token_type: str,
        lifetime: timedelta,
        extra_claims: Optional[dict] = None,
    ) -> str:
        now = datetime.now(timezone.utc)
        claims = {
            "sub": str(user_id),
            "type": token_type,
            "jti": uuid.uuid4().hex,
            "iat": now,
            "exp": now + lifetime,
        }
        if extra_claims:
            claims.update(extra_claims)
        return jwt.encode(claims, self.secret_key, algorithm=self.algorithm)

    def create_access_token(self, user_id: uuid.UUID | str, role: UserRole | str) -> str:
        """Create a short-lived access token carrying the user's role."""
        role_value = role.value if isinstance(role, UserRole) else UserRole(role).value
        return self._encode(
            user_id, ACCESS_TOKEN_TYPE, self.access_token_expire, {"role": role_value}
        )

    def create_refresh_token(self, user_id: uuid.UUID | str) -> str:
        """Create a long-lived refresh token."""
        return self._encode(user_id, REFRESH_TOKEN_TYPE, self.refresh_token_expire)

    def create_token_pair(self, user: User) -> TokenPair:
        """Issue a new access + refresh token pair for ``user``."""
        return TokenPair(
            access_token=self.create_access_token(user.id, user.role),
            refresh_token=self.create_refresh_token(user.id),
            expires_in=int(self.access_token_expire.total_seconds()),
        )

    # ------------------------------------------------------------------ #
    # Token verification
    # ------------------------------------------------------------------ #
    def verify_token(self, token: str, expected_type: str = ACCESS_TOKEN_TYPE) -> TokenPayload:
        """Decode and validate a token.

        Checks signature, expiry, required claims and token type.

        Raises:
            InvalidTokenError: if any check fails.
        """
        if not token:
            raise InvalidTokenError("Token is missing")
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
        except JWTError as exc:
            raise InvalidTokenError("Token is invalid or expired") from exc

        if payload.get("type") != expected_type:
            raise InvalidTokenError(f"Expected a {expected_type} token")

        try:
            user_id = uuid.UUID(str(payload["sub"]))
            jti = str(payload["jti"])
            issued_at = datetime.fromtimestamp(int(payload["iat"]), tz=timezone.utc)
            expires_at = datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc)
            role = UserRole(payload["role"]) if "role" in payload else None
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidTokenError("Token claims are malformed") from exc

        if expected_type == ACCESS_TOKEN_TYPE and role is None:
            raise InvalidTokenError("Access token is missing a role")

        return TokenPayload(
            user_id=user_id,
            token_type=expected_type,
            jti=jti,
            issued_at=issued_at,
            expires_at=expires_at,
            role=role,
        )

    async def get_user_from_token(self, session: AsyncSession, token: str) -> User:
        """Verify an access token and load the user it belongs to.

        Raises:
            InvalidTokenError: if the token fails verification.
            UserNotFoundError: if the user no longer exists.
        """
        payload = self.verify_token(token, ACCESS_TOKEN_TYPE)
        user = await session.get(User, payload.user_id)
        if user is None:
            raise UserNotFoundError("User for token not found")
        return user

    # ------------------------------------------------------------------ #
    # Refresh
    # ------------------------------------------------------------------ #
    async def refresh_tokens(
        self,
        session: AsyncSession,
        refresh_token: str,
        revocation_store: Optional["TokenRevocationStore"] = None,
    ) -> TokenPair:
        """Exchange a valid refresh token for a new token pair.

        The user is reloaded so the new access token reflects their current
        role, and deleted users cannot refresh. When ``revocation_store`` is
        given (the API always passes it), the used refresh token is revoked
        with an atomic check-and-set before the new pair is issued, so each
        refresh token works exactly once and a reused or logged-out refresh
        token is rejected. Without a store no revocation happens.

        Raises:
            InvalidTokenError: if the token fails verification or was revoked.
            UserNotFoundError: if the user no longer exists.
            RevocationStoreError: if the revocation store is unavailable.
        """
        payload = self.verify_token(refresh_token, REFRESH_TOKEN_TYPE)
        user = await session.get(User, payload.user_id)
        if user is None:
            raise UserNotFoundError("User for token not found")
        if revocation_store is not None:
            if not await revocation_store.revoke(payload.jti, payload.expires_at):
                logger.warning("Reuse of revoked refresh token for user %s", payload.user_id)
                raise InvalidTokenError("Refresh token has been revoked")
        return self.create_token_pair(user)


_auth_service: Optional[AuthService] = None


def get_auth_service() -> AuthService:
    """Return the process-wide AuthService (usable as a FastAPI dependency)."""
    global _auth_service
    if _auth_service is None:
        _auth_service = AuthService.from_settings()
    return _auth_service
