"""Unit tests for the Topic Mapper service (task 8.4, Req 2.1, 2.2, 2.3, 2.5).

Runs the real LangGraph workflows against in-memory SQLite, a real
``LocalFileStorage`` and scripted fake chat/embedding models (no network).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Sequence

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage
from sqlalchemy import MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.topic_mapper import (
    ContentMappingError,
    ITopicMapper,
    TopicExtractionError,
    TopicMapper,
    TopicMapperError,
    build_topic_tree,
)
from backend.ai.workflows import topic_workflow as tw
from backend.ai.workflows.topic_mapping_workflow import (
    REASON_NO_CANDIDATES,
    REVIEW_METADATA_KEY,
)
from backend.database.base import Base
from backend.infrastructure.embeddings import EmbeddingAPIError, IEmbeddingModel
from backend.infrastructure.file_storage import LocalFileStorage
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.models.user import User, UserRole

SECRET = "sk-secret-123 db01.internal"

SYLLABUS = "BIOLOGY\n1 Cells\n1.1 Mitochondria\n2 Plants\n2.1 Photosynthesis\n"
EXTRACTION_REPLY = {
    "subject": "Biology",
    "topics": [
        {"name": "Cells", "source_section": "1"},
        {"name": "Mitochondria", "source_section": "1.1"},
        {"name": "Plants", "source_section": "2"},
        {"name": "Photosynthesis", "source_section": "2.1"},
    ],
}
HIERARCHY_REPLY = {
    "topics": [
        {"name": "Cells", "parent": None, "level": 1},
        {"name": "Mitochondria", "parent": "Cells", "level": 2},
        {"name": "Plants", "parent": None, "level": 1},
        {"name": "Photosynthesis", "parent": "Plants", "level": 2},
    ]
}
KEYWORDS = ("photosynthesis", "mitochondria", "genetics")
CHUNK_TEXTS = [
    "Photosynthesis converts light into chemical energy. Photosynthesis needs light.",
    "Mitochondria produce ATP. Mitochondria are the powerhouse of the cell.",
    "The exam is on Friday at nine in room four.",
]
RELEVANT = {"is_relevant": True, "confidence": 0.9, "reasoning": "covers it"}


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in ("users", "documents", "content_chunks", "topics", "topic_content_mappings"):
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


# --------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------- #
class FakeChatModel:
    """Pops scripted replies in order; when empty, answers relevance checks."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls = 0

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else RELEVANT
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def _keyword_vector(text: str) -> list[float]:
    lower = text.lower()
    return [float(lower.count(k)) for k in KEYWORDS] + [0.1]


class KeywordEmbeddingModel(IEmbeddingModel):
    provider = "fake"
    model_name = "keyword"
    dimension = len(KEYWORDS) + 1

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.calls = 0

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise EmbeddingAPIError(SECRET)
        return [_keyword_vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return _keyword_vector(text)


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)
    await engine.dispose()


@pytest_asyncio.fixture
async def session(factory) -> AsyncIterator[AsyncSession]:
    async with factory() as s:
        yield s


@pytest.fixture
def storage(tmp_path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "uploads")


def _user() -> User:
    return User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4().hex}@example.com",
        password_hash="x",
        full_name="Student",
        role=UserRole.STUDENT,
    )


async def _document(session, storage, user, doc_type, content: bytes = b"x") -> Document:
    stored = await storage.upload(
        content, user_id=user.id, original_filename="file.txt", content_type="text/plain"
    )
    doc = Document(
        id=uuid.uuid4(),
        user_id=user.id,
        file_name="file.txt",
        file_path=stored.key,
        file_size=len(content),
        mime_type="text/plain",
        document_type=doc_type,
        upload_status=UploadStatus.COMPLETED,
        metadata_={},
    )
    session.add(doc)
    await session.commit()
    return doc


@pytest_asyncio.fixture
async def user(session) -> User:
    u = _user()
    session.add(u)
    await session.commit()
    return u


@pytest_asyncio.fixture
async def syllabus(session, storage, user) -> Document:
    return await _document(session, storage, user, DocumentType.SYLLABUS, SYLLABUS.encode())


@pytest_asyncio.fixture
async def notes(session, storage, user) -> Document:
    doc = await _document(session, storage, user, DocumentType.NOTES)
    session.add_all(
        ContentChunk(
            id=uuid.uuid4(), document_id=doc.id, chunk_index=i, content=text,
            content_hash=f"{i:064d}", token_count=10, metadata_={},
        )
        for i, text in enumerate(CHUNK_TEXTS)
    )
    await session.commit()
    return doc


def _mapper(session, storage=None, llm=None, embedding_model=None, **kw) -> tuple[TopicMapper, SleepRecorder]:
    sleep = SleepRecorder()
    mapper = TopicMapper(
        session,
        llm=llm or FakeChatModel(),
        storage=storage,
        embedding_model=embedding_model,
        sleep=sleep,
        **kw,
    )
    return mapper, sleep


def _names(hierarchy) -> dict[str, list[str]]:
    return {n.name: [c.name for c in n.children] for n in hierarchy.iter_nodes()}


# --------------------------------------------------------------------- #
# extract_topics
# --------------------------------------------------------------------- #
async def test_mapper_implements_interface(session):
    mapper, _ = _mapper(session)
    assert isinstance(mapper, ITopicMapper)


async def test_extract_topics_returns_saved_hierarchy(session, storage, syllabus, user):
    """Req 2.1 / 2.3: syllabus topics come back as a parent-child tree."""
    mapper, _ = _mapper(session, storage, FakeChatModel(EXTRACTION_REPLY, HIERARCHY_REPLY))

    tree = await mapper.extract_topics(str(syllabus.id))

    assert tree.user_id == user.id
    assert tree.syllabus_document_id == syllabus.id
    assert [r.name for r in tree.roots] == ["Cells", "Plants"]
    assert _names(tree)["Cells"] == ["Mitochondria"]
    assert _names(tree)["Plants"] == ["Photosynthesis"]
    child = tree.roots[0].children[0]
    assert child.level == 2 and child.parent_id == tree.roots[0].id
    assert tree.total_topics == 4


async def test_extract_topics_retries_provider_errors(session, storage, syllabus):
    llm = FakeChatModel(RuntimeError(SECRET), EXTRACTION_REPLY, HIERARCHY_REPLY)
    mapper, sleep = _mapper(session, storage, llm, retry_base_delay=0.5)

    tree = await mapper.extract_topics(syllabus.id)

    assert tree.total_topics == 4
    assert sleep.delays == [0.5]


async def test_extract_topics_gives_up_with_safe_message(session, storage, syllabus):
    llm = FakeChatModel(*[RuntimeError(SECRET)] * 3)
    mapper, sleep = _mapper(session, storage, llm, max_attempts=3, retry_base_delay=1)

    with pytest.raises(TopicExtractionError) as info:
        await mapper.extract_topics(syllabus.id)

    assert info.value.user_message == tw.MSG_LLM_FAILED
    assert SECRET not in str(info.value)
    assert llm.calls == 3
    assert sleep.delays == [1, 2]


async def test_extract_topics_permanent_error_is_not_retried(session, storage, notes):
    llm = FakeChatModel()
    mapper, sleep = _mapper(session, storage, llm)

    with pytest.raises(TopicExtractionError) as info:
        await mapper.extract_topics(notes.id)

    assert info.value.user_message == tw.MSG_NOT_SYLLABUS
    assert llm.calls == 0 and sleep.delays == []


async def test_extract_topics_rejects_other_users_and_bad_ids(session, storage, syllabus):
    mapper, _ = _mapper(session, storage)
    with pytest.raises(TopicExtractionError):
        await mapper.extract_topics(syllabus.id, user_id=uuid.uuid4())
    with pytest.raises(TopicExtractionError):
        await mapper.extract_topics("not-a-uuid")
    with pytest.raises(TopicExtractionError):
        await mapper.extract_topics(uuid.uuid4())


# --------------------------------------------------------------------- #
# map_content_to_topics
# --------------------------------------------------------------------- #
async def _seed_topics(session, user, syllabus) -> dict[str, Topic]:
    topics = {
        name: Topic(
            id=uuid.uuid4(), user_id=user.id, syllabus_document_id=syllabus.id,
            name=name, full_path=f"Biology > {name}", hierarchy_level=1, metadata_={},
        )
        for name in ("Photosynthesis", "Mitochondria", "Genetics")
    }
    session.add_all(topics.values())
    await session.commit()
    return topics


async def test_map_content_commits_mappings_and_flags(factory, session, user, syllabus, notes):
    """Req 2.2 / 2.5: chunks get topic mappings; unmatched chunks are flagged."""
    topics = await _seed_topics(session, user, syllabus)
    mapper, _ = _mapper(session, embedding_model=KeywordEmbeddingModel())

    result = await mapper.map_content(notes.id, syllabus.id, user_id=user.id)

    by_topic = {m.topic_id for m in result.mappings}
    assert by_topic == {topics["Photosynthesis"].id, topics["Mitochondria"].id}
    assert all(m.method == MappingMethod.LLM_VERIFIED and 0 <= m.confidence <= 1
               for m in result.mappings)
    assert len(result.review_flags) == 1
    assert result.review_flags[0].reason == REASON_NO_CANDIDATES

    # Committed: visible from a fresh session.
    async with factory() as other:
        saved = list((await other.scalars(select(TopicContentMapping))).all())
        flagged = (await other.scalars(
            select(ContentChunk).where(ContentChunk.chunk_index == 2)
        )).one()
    assert len(saved) == 2
    assert flagged.metadata_[REVIEW_METADATA_KEY]["needs_review"] is True

    assert {m.topic_id for m in await mapper.get_mappings(notes.id)} == by_topic


async def test_map_content_to_topics_returns_mapping_list(session, user, syllabus, notes):
    await _seed_topics(session, user, syllabus)
    mapper, _ = _mapper(session, embedding_model=KeywordEmbeddingModel())

    mappings = await mapper.map_content_to_topics(str(notes.id), str(syllabus.id))

    assert len(mappings) == 2


async def test_map_content_retries_embedding_failures(session, user, syllabus, notes):
    await _seed_topics(session, user, syllabus)
    embedder = KeywordEmbeddingModel(failures=1)
    mapper, sleep = _mapper(session, embedding_model=embedder)

    mappings = await mapper.map_content_to_topics(notes.id, syllabus.id)

    assert len(mappings) == 2 and embedder.calls == 2 and len(sleep.delays) == 1


async def test_map_content_raises_after_retries_without_saving(session, user, syllabus, notes):
    await _seed_topics(session, user, syllabus)
    mapper, _ = _mapper(session, embedding_model=KeywordEmbeddingModel(failures=5), max_attempts=2)

    with pytest.raises(ContentMappingError) as info:
        await mapper.map_content_to_topics(notes.id, syllabus.id)

    assert SECRET not in info.value.user_message
    assert (await session.scalars(select(TopicContentMapping))).all() == []


async def test_map_content_without_topics_is_not_retried(session, syllabus, notes):
    embedder = KeywordEmbeddingModel()
    mapper, sleep = _mapper(session, embedding_model=embedder)

    with pytest.raises(ContentMappingError):
        await mapper.map_content_to_topics(notes.id, syllabus.id)

    assert sleep.delays == [] and embedder.calls == 0


async def test_map_content_rejects_other_users_document(session, user, syllabus, notes):
    await _seed_topics(session, user, syllabus)
    mapper, _ = _mapper(session, embedding_model=KeywordEmbeddingModel())

    with pytest.raises(ContentMappingError) as info:
        await mapper.map_content(notes.id, syllabus.id, user_id=uuid.uuid4())
    assert "not found" in info.value.user_message


# --------------------------------------------------------------------- #
# get_topic_tree / build_topic_tree
# --------------------------------------------------------------------- #
async def test_get_topic_tree_filters_by_user_and_syllabus(session, storage, user, syllabus):
    root = Topic(id=uuid.uuid4(), user_id=user.id, syllabus_document_id=syllabus.id,
                 name="Cells", full_path="Cells", hierarchy_level=1, metadata_={})
    child = Topic(id=uuid.uuid4(), user_id=user.id, syllabus_document_id=syllabus.id,
                  parent_topic_id=root.id, name="Mitochondria",
                  full_path="Cells > Mitochondria", hierarchy_level=2, metadata_={})
    other_syllabus = await _document(session, storage, user, DocumentType.SYLLABUS)
    extra = Topic(id=uuid.uuid4(), user_id=user.id, syllabus_document_id=other_syllabus.id,
                  name="Algebra", full_path="Algebra", hierarchy_level=1, metadata_={})
    stranger = _user()
    foreign = Topic(id=uuid.uuid4(), user_id=stranger.id, name="Secret", hierarchy_level=1,
                    metadata_={})
    session.add_all([root, child, extra, stranger, foreign])
    await session.commit()
    mapper, _ = _mapper(session)

    full = await mapper.get_topic_tree(str(user.id))
    one = await mapper.get_topic_tree(user.id, syllabus_document_id=syllabus.id)

    assert sorted(r.name for r in full.roots) == ["Algebra", "Cells"]
    assert full.total_topics == 3
    assert [r.name for r in one.roots] == ["Cells"]
    assert one.find(child.id).parent_id == root.id
    assert (await mapper.get_topic_tree(uuid.uuid4())).roots == []
    with pytest.raises(TopicMapperError):
        await mapper.get_topic_tree("bad-id")


def _row(name, parent=None, level=1) -> Topic:
    return Topic(id=uuid.uuid4(), user_id=uuid.uuid4(), name=name,
                 parent_topic_id=parent.id if parent else None, hierarchy_level=level)


def test_build_topic_tree_handles_orphans_and_cycles():
    a = _row("A")
    b = _row("B", a, 2)
    c = _row("C", b, 3)
    orphan = _row("Orphan")
    orphan.parent_topic_id = uuid.uuid4()  # parent not loaded
    x = _row("X")
    y = _row("Y", x)
    x.parent_topic_id = y.id  # cycle X <-> Y

    tree = build_topic_tree([a, b, c, orphan, x, y], user_id=uuid.uuid4())

    assert [r.name for r in tree.roots] == ["A", "Orphan", "X"]
    assert [n.level for n in tree.iter_nodes()] == [1, 2, 3, 1, 1, 2]
    assert tree.find(orphan.id).parent_id is None
    assert tree.total_topics == 6
