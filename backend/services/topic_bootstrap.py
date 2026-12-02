"""Create usable document topics when no LLM topic map exists.

Every successfully processed upload needs at least one selectable topic so a
student can generate a first quiz.  The normal TopicMapper may later replace
or supplement these document-level topics with a richer hierarchy.  This
module provides a deterministic fallback that needs no external LLM.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.document import ContentChunk, Document, UploadStatus
from backend.models.topic import MappingMethod, Topic, TopicContentMapping


def document_topic_name(file_name: str) -> str:
    """Turn an uploaded filename into a concise, human-readable topic name."""
    stem = Path(file_name).stem
    label = re.sub(r"[_-]+", " ", stem).strip()
    return (label or "Uploaded material")[:255]


async def ensure_document_topic(
    session: AsyncSession,
    document: Document,
    chunks: Iterable[ContentChunk],
) -> Topic | None:
    """Ensure ``document`` has a fallback topic mapped to every supplied chunk.

    The operation is idempotent for a processing run.  Reprocessing replaces
    chunks and mappings, while retaining the existing document topic.
    """
    rows = list(chunks)
    if not rows:
        return None

    topic = await session.scalar(
        select(Topic).where(
            Topic.user_id == document.user_id,
            Topic.syllabus_document_id == document.id,
        )
    )
    if topic is None:
        name = document_topic_name(document.file_name)
        topic = Topic(
            id=uuid.uuid4(),
            user_id=document.user_id,
            syllabus_document_id=document.id,
            name=name,
            description=f"Material uploaded from {document.file_name}",
            importance=1.0,
            hierarchy_level=1,
            full_path=name,
            metadata_={"source": "document_fallback"},
        )
        session.add(topic)
        await session.flush()

    session.add_all(
        [
            TopicContentMapping(
                id=uuid.uuid4(),
                topic_id=topic.id,
                chunk_id=chunk.id,
                confidence_score=1.0,
                mapping_method=MappingMethod.KEYWORD,
            )
            for chunk in rows
        ]
    )
    return topic


async def backfill_user_document_topics(
    session: AsyncSession, user_id: uuid.UUID
) -> int:
    """Map legacy processed uploads that have no topic mapping yet.

    This is intentionally conservative: a document with any existing mapping
    is left to its richer TopicMapper output.  The function returns the number
    of fallback topics created.
    """
    documents = list(
        (
            await session.scalars(
                select(Document)
                .where(
                    Document.user_id == user_id,
                    Document.upload_status == UploadStatus.COMPLETED,
                )
                .order_by(Document.uploaded_at, Document.id)
            )
        ).all()
    )
    created = 0
    for document in documents:
        chunks = list(
            (
                await session.scalars(
                    select(ContentChunk)
                    .where(ContentChunk.document_id == document.id)
                    .order_by(ContentChunk.chunk_index)
                )
            ).all()
        )
        if not chunks:
            continue
        has_mapping = await session.scalar(
            select(TopicContentMapping.id)
            .join(ContentChunk, TopicContentMapping.chunk_id == ContentChunk.id)
            .where(ContentChunk.document_id == document.id)
            .limit(1)
        )
        if has_mapping is not None:
            continue
        if await ensure_document_topic(session, document, chunks) is not None:
            created += 1
    if created:
        await session.commit()
    return created
