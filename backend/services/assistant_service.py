"""Wiring of the conversational assistant for the API (task 20.3).

``get_assistant`` is the FastAPI dependency that builds a request-scoped
``Assistant`` (``backend.ai.assistant_service.build_assistant``) on the
request's database session. A misconfigured embedding model or vector store
gives a 503 ``ASSISTANT_UNAVAILABLE`` response. Tests replace it with
``app.dependency_overrides``.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.assistant_service import (
    Assistant,
    AssistantUnavailableError,
    build_assistant,
)
from backend.database.base import get_db_session


async def get_assistant(
    session: AsyncSession = Depends(get_db_session),
) -> Assistant:
    """FastAPI dependency: an ``Assistant`` on the request's session."""
    try:
        return build_assistant(session)
    except AssistantUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "ASSISTANT_UNAVAILABLE", "message": exc.user_message},
        ) from None


__all__ = ["get_assistant"]
