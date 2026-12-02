"""Authenticated topic discovery for quiz generation.

Topics are returned only for the current user.  Listing also performs the
idempotent fallback mapping for processed legacy uploads so a first quiz can
be generated without manually copying topic IDs.
"""

import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.dependencies import get_current_user, require_permission
from backend.core.permissions import Permission
from backend.database.base import get_db_session
from backend.models.topic import Topic
from backend.models.user import User
from backend.services.topic_bootstrap import backfill_user_document_topics

router = APIRouter(prefix="/topics", tags=["topics"])


class TopicSummaryResponse(BaseModel):
    topic_id: uuid.UUID
    topic_name: str
    full_path: str | None = None
    source_document_id: uuid.UUID | None = None


class TopicListResponse(BaseModel):
    topics: list[TopicSummaryResponse]


@router.get("", response_model=TopicListResponse, responses={401: {"description": "Not signed in"}})
@require_permission(Permission.READ_OWN_DATA)
async def list_topics(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> TopicListResponse:
    """List topics that the signed-in user can select for a quiz."""
    await backfill_user_document_topics(session, current_user.id)
    topics = list(
        (
            await session.scalars(
                select(Topic)
                .where(Topic.user_id == current_user.id)
                .order_by(Topic.name.asc(), Topic.id.asc())
            )
        ).all()
    )
    return TopicListResponse(
        topics=[
            TopicSummaryResponse(
                topic_id=topic.id,
                topic_name=topic.name,
                full_path=topic.full_path,
                source_document_id=topic.syllabus_document_id,
            )
            for topic in topics
        ]
    )
