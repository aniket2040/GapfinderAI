"""Topic Mapper service (design: "Topic Mapper Component").

``TopicMapper`` implements ``ITopicMapper`` on top of the two LangGraph
workflows:

* ``extract_topics`` runs the topic extraction graph
  (``backend.ai.workflows.topic_workflow``) on a syllabus document and
  returns the saved topics as a tree (Req 2.1, 2.3).
* ``map_content_to_topics`` runs the content mapping graph
  (``backend.ai.workflows.topic_mapping_workflow``) for one document against
  the topics of one syllabus, commits the result and returns the saved
  mappings. Chunks without a clear mapping are flagged for manual review by
  the workflow; ``map_content`` also returns those flags (Req 2.2, 2.5).
* ``get_topic_tree`` loads a user's topics and assembles them into a tree
  (Req 2.3).

Error handling: both workflows turn failures into a user-safe ``error``
message instead of raising. The service raises ``TopicMapperError`` (or a
subclass) carrying that message. Failures that may succeed on a second try
(LLM provider errors, embedding errors, database errors) are retried with
exponential backoff; permanent ones (missing document, wrong document type,
no topics) are raised immediately.

Collaborators (session, file storage, chat model, embedding model) are
injected, so tests can pass fakes.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterator, Optional, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.workflows import topic_mapping_workflow as mapping_wf
from backend.ai.workflows import topic_workflow as extraction_wf
from backend.core.logging import get_logger
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.infrastructure.file_storage import IFileStorage
from backend.models.audit import AuditLogType
from backend.models.document import Document
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.services.audit_service import audit_log

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_ID = "The given id is not valid."
MSG_DOCUMENT_NOT_FOUND = "The document was not found."
MSG_INTERNAL = "Topic mapping failed due to an internal error. Please try again later."
MSG_MAPPING_FAILED = "Content could not be mapped to topics. Please try again later."

# Workflow errors worth retrying: provider, embedding and database failures.
_RETRYABLE_ERRORS = frozenset(
    {
        extraction_wf.MSG_STORAGE,
        extraction_wf.MSG_LLM_FAILED,
        extraction_wf.MSG_SAVE_FAILED,
        "Could not generate embeddings for content mapping.",
    }
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class TopicMapperError(Exception):
    """A topic mapper operation failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class TopicExtractionError(TopicMapperError):
    """Topic extraction from a syllabus failed."""


class ContentMappingError(TopicMapperError):
    """Mapping content chunks to topics failed."""


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #


@dataclass
class TopicNode:
    """One topic in a ``TopicHierarchy``; ``level`` is 1 for roots."""

    id: uuid.UUID
    name: str
    level: int
    full_path: Optional[str] = None
    description: Optional[str] = None
    importance: float = 1.0
    parent_id: Optional[uuid.UUID] = None
    syllabus_document_id: Optional[uuid.UUID] = None
    children: list[TopicNode] = field(default_factory=list)


@dataclass
class TopicHierarchy:
    """A forest of topics. Parents always come before their children."""

    user_id: uuid.UUID
    roots: list[TopicNode] = field(default_factory=list)
    syllabus_document_id: Optional[uuid.UUID] = None

    def iter_nodes(self) -> Iterator[TopicNode]:
        """Depth-first, pre-order walk over all nodes."""
        stack = list(reversed(self.roots))
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    @property
    def total_topics(self) -> int:
        return sum(1 for _ in self.iter_nodes())

    def find(self, topic_id: IdLike) -> Optional[TopicNode]:
        target = uuid.UUID(str(topic_id))
        return next((n for n in self.iter_nodes() if n.id == target), None)


@dataclass(frozen=True)
class ContentTopicMapping:
    """A saved chunk-topic association with its confidence score (Req 2.4)."""

    chunk_id: uuid.UUID
    topic_id: uuid.UUID
    confidence: float
    method: MappingMethod


@dataclass(frozen=True)
class ContentMappingResult:
    """Saved mappings plus chunks flagged for manual review (Req 2.5)."""

    document_id: uuid.UUID
    mappings: list[ContentTopicMapping]
    review_flags: list[mapping_wf.ReviewFlag]


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


def _audit_hierarchy_output(tree: TopicHierarchy) -> dict[str, Any]:
    """What the audit trail keeps of an extracted topic tree (Req 11.6)."""
    return {
        "syllabus_document_id": tree.syllabus_document_id,
        "total_topics": tree.total_topics,
        "topic_ids": [node.id for node in tree.iter_nodes()],
    }


def _audit_mapping_output(result: ContentMappingResult) -> dict[str, Any]:
    """What the audit trail keeps of a content mapping (Req 2.4, 11.6)."""
    return {
        "document_id": result.document_id,
        "mappings": len(result.mappings),
        "review_flags": len(result.review_flags),
        "topic_ids": sorted({str(m.topic_id) for m in result.mappings}),
    }


def _audit_mapping_confidence(result: ContentMappingResult) -> Optional[dict[str, Any]]:
    scores = [m.confidence for m in result.mappings]
    if not scores:
        return None
    return {"mean": sum(scores) / len(scores), "min": min(scores), "max": max(scores)}


class ITopicMapper(ABC):
    @abstractmethod
    async def extract_topics(self, syllabus_document_id: str) -> TopicHierarchy:
        """Extract topics from a syllabus document"""

    @abstractmethod
    async def map_content_to_topics(
        self, document_id: str, topic_hierarchy_id: str
    ) -> list[ContentTopicMapping]:
        """Map document chunks to syllabus topics"""

    @abstractmethod
    async def get_topic_tree(self, user_id: str) -> TopicHierarchy:
        """Retrieve the full topic hierarchy for a user"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _parse_id(value: IdLike, error_cls: type[TopicMapperError]) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise error_cls(MSG_INVALID_ID) from None


def build_topic_tree(
    topics: list[Topic],
    *,
    user_id: uuid.UUID,
    syllabus_document_id: Optional[uuid.UUID] = None,
) -> TopicHierarchy:
    """Assemble ``Topic`` rows into a tree.

    Topics whose parent is not among ``topics`` become roots. If the parent
    links contain a cycle, the cycle is cut at its first topic in input
    order, which becomes a root. Siblings keep their order in ``topics``.
    Levels are recomputed from the tree depth so they always agree with it.
    """
    by_id = {t.id: t for t in topics}
    children: dict[Optional[uuid.UUID], list[uuid.UUID]] = {}
    for t in topics:
        parent = t.parent_topic_id if t.parent_topic_id in by_id else None
        children.setdefault(parent, []).append(t.id)

    visited: set[uuid.UUID] = set()

    def build(topic_id: uuid.UUID, level: int) -> TopicNode:
        visited.add(topic_id)
        t = by_id[topic_id]
        node = TopicNode(
            id=t.id,
            name=t.name,
            level=level,
            full_path=t.full_path,
            description=t.description,
            importance=t.importance if t.importance is not None else 1.0,
            parent_id=t.parent_topic_id if level > 1 else None,
            syllabus_document_id=t.syllabus_document_id,
        )
        for child_id in children.get(topic_id, []):
            if child_id not in visited:
                node.children.append(build(child_id, level + 1))
        return node

    roots = [build(tid, 1) for tid in children.get(None, [])]
    # Topics only reachable through a cycle.
    for t in topics:
        if t.id not in visited:
            roots.append(build(t.id, 1))
    return TopicHierarchy(
        user_id=user_id, roots=roots, syllabus_document_id=syllabus_document_id
    )


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class TopicMapper(ITopicMapper):
    """``ITopicMapper`` backed by the topic extraction and mapping workflows."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        llm: Any,
        storage: Optional[IFileStorage] = None,
        embedding_model: Optional[IEmbeddingModel] = None,
        mapping_config: Optional[mapping_wf.ContentMappingConfig] = None,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        self._llm = llm
        self._storage = storage
        self._embedding_model = embedding_model
        self._mapping_config = mapping_config or mapping_wf.ContentMappingConfig()
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    # Public API --------------------------------------------------------

    @audit_log(
        AuditLogType.TOPIC_MAPPED,
        "topics_extracted",
        component="topic_mapper",
        resource_type="document",
        resource_id="syllabus_document_id",
        output=_audit_hierarchy_output,
    )
    async def extract_topics(
        self, syllabus_document_id: IdLike, *, user_id: Optional[IdLike] = None
    ) -> TopicHierarchy:
        """Extract and save the topic tree of a syllabus (Req 2.1, 2.3).

        When ``user_id`` is given, the syllabus must belong to that user.

        Raises:
            TopicExtractionError: the document is missing, not a syllabus,
                has no topics, or extraction kept failing after retries.
        """
        if self._storage is None:
            raise RuntimeError("TopicMapper needs file storage to extract topics")
        document_id = _parse_id(syllabus_document_id, TopicExtractionError)
        owner_id = await self._check_owner(document_id, user_id, TopicExtractionError)

        graph = extraction_wf.build_topic_extraction_workflow(
            self._session, self._storage, self._llm
        )

        async def attempt() -> dict:
            result = await graph.ainvoke({"document_id": str(document_id)})
            error = result.get("error")
            if error:
                raise TopicExtractionError(error, retryable=error in _RETRYABLE_ERRORS)
            return result

        result = await self._with_retry(
            attempt, TopicExtractionError, operation="topic extraction", ref=document_id
        )
        logger.info(
            "Extracted %d topics from syllabus %s",
            len(result.get("saved_topic_ids") or []),
            document_id,
        )
        return await self._load_tree(
            uuid.UUID(result.get("user_id") or str(owner_id)),
            syllabus_document_id=document_id,
        )

    async def map_content_to_topics(
        self,
        document_id: IdLike,
        topic_hierarchy_id: Optional[IdLike],
        *,
        user_id: Optional[IdLike] = None,
    ) -> list[ContentTopicMapping]:
        """Map a document's chunks to the topics of a syllabus (Req 2.2).

        ``topic_hierarchy_id`` is the syllabus document id whose topics are
        candidates; ``None`` uses all of the user's topics.
        """
        result = await self.map_content(document_id, topic_hierarchy_id, user_id=user_id)
        return result.mappings

    @audit_log(
        AuditLogType.TOPIC_MAPPED,
        "content_mapped",
        component="topic_mapper",
        resource_type="document",
        resource_id="document_id",
        output=_audit_mapping_output,
        confidence=_audit_mapping_confidence,
    )
    async def map_content(
        self,
        document_id: IdLike,
        topic_hierarchy_id: Optional[IdLike],
        *,
        user_id: Optional[IdLike] = None,
    ) -> ContentMappingResult:
        """Like ``map_content_to_topics`` but also returns review flags (Req 2.5).

        When ``user_id`` is given, the document must belong to that user.
        The mappings are committed before returning.

        Raises:
            ContentMappingError: invalid ids, missing document or topics, or
                mapping kept failing after retries.
        """
        if self._embedding_model is None:
            raise RuntimeError("TopicMapper needs an embedding model to map content")
        doc_id = _parse_id(document_id, ContentMappingError)
        syllabus_id = (
            _parse_id(topic_hierarchy_id, ContentMappingError)
            if topic_hierarchy_id is not None
            else None
        )
        owner_id = await self._check_owner(doc_id, user_id, ContentMappingError)

        deps = mapping_wf.ContentMappingDeps(
            session=self._session,
            embedding_model=self._embedding_model,
            llm=self._llm,
            config=self._mapping_config,
        )
        graph = mapping_wf.build_content_mapping_workflow(deps)
        state: mapping_wf.ContentMappingState = {
            "user_id": owner_id,
            "document_id": doc_id,
            "syllabus_document_id": syllabus_id,
        }

        async def attempt() -> dict:
            try:
                result = await graph.ainvoke(dict(state))
            except Exception:
                await self._session.rollback()
                raise
            error = result.get("error")
            if error:
                await self._session.rollback()
                raise ContentMappingError(error, retryable=error in _RETRYABLE_ERRORS)
            try:
                await self._session.commit()
            except Exception:
                await self._session.rollback()
                raise
            return result

        result = await self._with_retry(
            attempt, ContentMappingError, operation="content mapping", ref=doc_id
        )
        mappings = [
            ContentTopicMapping(
                chunk_id=m.chunk_id,
                topic_id=m.topic_id,
                confidence=m.confidence,
                method=m.method,
            )
            for m in result.get("mappings") or []
        ]
        flags = list(result.get("review_flags") or [])
        logger.info(
            "Mapped document %s: %d mappings, %d chunks flagged for review",
            doc_id,
            len(mappings),
            len(flags),
        )
        return ContentMappingResult(document_id=doc_id, mappings=mappings, review_flags=flags)

    async def get_topic_tree(
        self, user_id: IdLike, *, syllabus_document_id: Optional[IdLike] = None
    ) -> TopicHierarchy:
        """Return the user's topics as a tree, optionally for one syllabus."""
        uid = _parse_id(user_id, TopicMapperError)
        syllabus_id = (
            _parse_id(syllabus_document_id, TopicMapperError)
            if syllabus_document_id is not None
            else None
        )
        return await self._load_tree(uid, syllabus_document_id=syllabus_id)

    async def get_mappings(self, document_id: IdLike) -> list[ContentTopicMapping]:
        """Saved mappings for the chunks of a document."""
        from backend.models.document import ContentChunk

        doc_id = _parse_id(document_id, ContentMappingError)
        rows = await self._session.scalars(
            select(TopicContentMapping)
            .join(ContentChunk, ContentChunk.id == TopicContentMapping.chunk_id)
            .where(ContentChunk.document_id == doc_id)
            .order_by(ContentChunk.chunk_index, TopicContentMapping.confidence_score.desc())
        )
        return [
            ContentTopicMapping(
                chunk_id=r.chunk_id,
                topic_id=r.topic_id,
                confidence=r.confidence_score,
                method=r.mapping_method,
            )
            for r in rows
        ]

    # Internals ---------------------------------------------------------

    async def _check_owner(
        self,
        document_id: uuid.UUID,
        user_id: Optional[IdLike],
        error_cls: type[TopicMapperError],
    ) -> uuid.UUID:
        """Return the document owner; raise if missing or owned by someone else."""
        owner = await self._session.scalar(
            select(Document.user_id).where(Document.id == document_id)
        )
        if owner is None:
            raise error_cls(MSG_DOCUMENT_NOT_FOUND)
        if user_id is not None and owner != _parse_id(user_id, error_cls):
            # Same message as a missing document: do not reveal other users' ids.
            raise error_cls(MSG_DOCUMENT_NOT_FOUND)
        return owner

    async def _load_tree(
        self, user_id: uuid.UUID, *, syllabus_document_id: Optional[uuid.UUID]
    ) -> TopicHierarchy:
        stmt = select(Topic).where(Topic.user_id == user_id)
        if syllabus_document_id is not None:
            stmt = stmt.where(Topic.syllabus_document_id == syllabus_document_id)
        stmt = stmt.order_by(Topic.hierarchy_level, Topic.created_at, Topic.full_path, Topic.name)
        topics = list((await self._session.scalars(stmt)).all())
        return build_topic_tree(
            topics, user_id=user_id, syllabus_document_id=syllabus_document_id
        )

    async def _with_retry(
        self,
        attempt: Callable[[], Awaitable[dict]],
        error_cls: type[TopicMapperError],
        *,
        operation: str,
        ref: uuid.UUID,
    ) -> dict:
        """Run ``attempt``, retrying retryable failures with exponential backoff.

        Unexpected exceptions are treated as retryable; after the last
        attempt they become ``error_cls`` with a generic message, so internal
        details never reach the caller.
        """
        for number in range(1, self._max_attempts + 1):
            try:
                return await attempt()
            except TopicMapperError as exc:
                if not exc.retryable or number == self._max_attempts:
                    raise
                logger.warning(
                    "%s for %s failed (attempt %d/%d): %s",
                    operation, ref, number, self._max_attempts, exc.user_message,
                )
            except Exception:
                logger.exception(
                    "%s for %s raised (attempt %d/%d)",
                    operation, ref, number, self._max_attempts,
                )
                if number == self._max_attempts:
                    message = MSG_INTERNAL if error_cls is TopicExtractionError else MSG_MAPPING_FAILED
                    raise error_cls(message, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover
