"""Role-based access control: roles, permissions and their mapping.

``Role`` is the same enum stored on ``User.role`` (``UserRole``), so there is
a single source of truth for role values.

Privacy (Requirement 9.3): teachers get ``READ_CLASS_ANALYTICS`` (aggregated,
class-level data) but not ``READ_STUDENT_DATA`` (an individual student's
records). Only admins can read individual student data.
"""

from __future__ import annotations

from enum import Enum
from types import MappingProxyType
from typing import Mapping, Optional

from backend.models.user import UserRole

Role = UserRole


class Permission(str, Enum):
    """Actions a user may be allowed to perform."""

    READ_OWN_DATA = "read:own_data"
    WRITE_OWN_DATA = "write:own_data"
    # Aggregated class-level analytics only; no per-student records.
    READ_CLASS_ANALYTICS = "read:class_analytics"
    MANAGE_CLASSES = "manage:classes"
    # Individual student records (scores, answers, gap reports).
    READ_STUDENT_DATA = "read:student_data"
    ADMIN_ACCESS = "admin:access"


ROLE_PERMISSIONS: Mapping[Role, frozenset[Permission]] = MappingProxyType(
    {
        Role.STUDENT: frozenset(
            {Permission.READ_OWN_DATA, Permission.WRITE_OWN_DATA}
        ),
        Role.TEACHER: frozenset(
            {
                Permission.READ_OWN_DATA,
                Permission.WRITE_OWN_DATA,
                Permission.READ_CLASS_ANALYTICS,
                Permission.MANAGE_CLASSES,
            }
        ),
        Role.ADMIN: frozenset(Permission),
    }
)


def _coerce_role(role: Role | str | None) -> Optional[Role]:
    if isinstance(role, Role):
        return role
    try:
        return Role(role)
    except (ValueError, TypeError):
        return None


def get_permissions(role: Role | str | None) -> frozenset[Permission]:
    """Return the permissions granted to ``role``.

    Unknown or missing roles get no permissions (fail closed).
    """
    resolved = _coerce_role(role)
    if resolved is None:
        return frozenset()
    return ROLE_PERMISSIONS.get(resolved, frozenset())


def has_permission(role: Role | str | None, permission: Permission) -> bool:
    """Return True if ``role`` is granted ``permission``."""
    return permission in get_permissions(role)
