"""Conversational assistant end to end against a live PostgreSQL (task 20.4).

Real components: the ``Assistant`` service, the compiled LangGraph assistant
workflow, ``RAGEngine`` with PostgreSQL full-text keyword search, weighted RRF
fusion, ``CrossEncoderReranker``, context assembly, citation extraction and
confidence scoring, and persistence of ``AssistantSession`` and
``AssistantMessage`` rows. Only the models are fakes: hashed bag-of-words
embeddings, a scripted cross-encoder and a chat model that reads the prompt it
is given (numbered ``<chunk>`` sources, the ``<conversation>`` block and the
question) and answers from the sources that share terms with the question.

Seed data: user A has calculus notes (chain rule, integration by parts, a
derivative definition) mapped to the "Calculus" topic and biology notes mapped
to "Biology". "Empty" is a topic of A without content. User B has a chunk that
repeats A's chain rule vocabulary, mapped to B's own topic.

Each test runs in one rolled-back transaction (fixture ``env`` from the RAG
integration tests). The service commits go to that transaction, and a second
or third ``AsyncSession`` on the same connection stands in for a separate
database session, so history is read back from the database and not from the
identity map of the session that wrote it. Tests are skipped when PostgreSQL
is unreachable.

Requirements: 7.1 (answers from the student's materials), 7.2 (synthesis
from several sources), 7.3 (citations), 7.4 ("not available" answers),
7.6 (stored query-response pairs, multi-turn context).
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.assistant_service import (
    Assistant,
    AssistantNotFoundError,
    AssistantSessionEndedError,
)
from backend.ai.prompts.rag_prompts import ASSISTANT_SYSTEM_PROMPT, NOT_AVAILABLE_MESSAGE
from backend.ai.rag_engine import RAGEngine
from backend.ai.retrieval.reranker import CrossEncoderReranker
from backend.infrastructure.vector_store import VectorRecord
from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
from backend.models.assistant import AssistantMessage, AssistantSession, MessageRole
from backend.models.document import DocumentType
from backend.models.topic import MappingMethod
from tests.integration.test_rag_engine_integration import (  # noqa: F401 - fixture
    Env,
    HashingEmbeddingModel,
    KeywordCrossEncoder,
    _tokens,
    env,
)

pytestmark = pytest.mark.requires_db


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #

_STOP = set(_tokens(
    "how are what is a an the to of and do does with for in it its that this "
    "can you me show again about related connect"
))
_QUESTION_RE = re.compile(r"Question: (.*)\Z", re.DOTALL)
_SOURCE_RE = re.compile(
    r"\[(\d+)\] Source: ([^\n]*)\n<chunk>\n(.*?)\n</chunk>", re.DOTALL
)
_CONVERSATION_RE = re.compile(r"<conversation>\n(.*?)\n</conversation>", re.DOTALL)


@dataclass
class ModelCall:
    system: str
    user: str
    question: str
    # marker -> (source header, chunk text)
    sources: dict[int, tuple[str, str]]
    cited: list[int]

    @property
    def conversation(self) -> Optional[str]:
        found = _CONVERSATION_RE.search(self.system)
        return found.group(1) if found else None

    @property
    def files(self) -> set[str]:
        return {header.split(",")[0] for header, _ in self.sources.values()}


@dataclass
class StudyChatModel:
    """Answers from the numbered sources that share a term with the question.

    One sentence per such source (its first sentence, cited with the source
    number). With no such source the reply is the fixed not-available text.
    ``extra_marker`` appends a citation of a source that does not exist.
    """

    extra_marker: Optional[int] = None
    calls: list[ModelCall] = field(default_factory=list)

    async def ainvoke(self, messages, **kwargs):
        system, user = messages[0].content, messages[1].content
        question = _QUESTION_RE.search(user).group(1).strip()
        sources = {
            int(n): (header, body) for n, header, body in _SOURCE_RE.findall(user)
        }
        terms = set(_tokens(question)) - _STOP
        cited = [n for n in sorted(sources) if terms & set(_tokens(sources[n][1]))]
        self.calls.append(ModelCall(system, user, question, sources, cited))
        if not cited:
            return AIMessage(content=NOT_AVAILABLE_MESSAGE)
        parts = [
            f"{sources[n][1].split('. ')[0].rstrip('.')} [{n}]." for n in cited
        ]
        if self.extra_marker is not None:
            parts.append(f"See also the notes [{self.extra_marker}].")
        return AIMessage(content=" ".join(parts))


class Clock:
    """Advances one second per call so stored times are distinct and ordered."""

    def __init__(self) -> None:
        self.now = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


# --------------------------------------------------------------------------- #
# Seed data
# --------------------------------------------------------------------------- #

CHAIN = (
    "The chain rule differentiates composite functions. "
    "Chain rule examples use derivatives of inner and outer functions."
)
PARTS = "Integration by parts reverses the product rule for integrals."
DERIV = (
    "A derivative measures the rate of change of a function. The derivative at a "
    "point is the slope of the tangent line, and the derivative of a sum is the "
    "sum of the derivatives."
)
PHOTO = "Photosynthesis converts light energy into chemical energy in chloroplasts."
MITO = "Mitochondria release energy from glucose through cellular respiration."
OTHER = "Chain rule derivatives notes that belong to another student."

# (key, owner, file, chunk_index, topic, text)
SEED = [
    ("chain", "A", "calculus.pdf", 0, "calculus", CHAIN),
    ("parts", "A", "calculus.pdf", 1, "calculus", PARTS),
    ("deriv", "A", "calculus.pdf", 2, "calculus", DERIV),
    ("photo", "A", "biology.pdf", 0, "biology", PHOTO),
    ("mito", "A", "biology.pdf", 1, "biology", MITO),
    ("other", "B", "b-notes.pdf", 0, "b_calculus", OTHER),
]

Q_DERIV = "How are derivatives related to the chain rule?"
Q_PHOTO = "What does photosynthesis do with light energy?"
Q_UNRELATED = "What is a black hole?"


@dataclass
class Seeded:
    users: dict[str, uuid.UUID]
    chunks: dict[str, uuid.UUID]
    docs: dict[str, uuid.UUID]  # file name -> document id
    topics: dict[str, uuid.UUID]

    def ids(self, *keys: str) -> set[str]:
        return {str(self.chunks[k]) for k in keys}

    def body_of(self, chunk_id: str) -> str:
        return next(body for key, *_, body in SEED if str(self.chunks[key]) == chunk_id)


async def _seed(env: Env, embedder: HashingEmbeddingModel) -> Seeded:
    db = env.session
    users = {n: User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
                     password_hash="x", full_name=n) for n in ("A", "B")}
    db.add_all(users.values())
    await db.flush()

    docs: dict[str, Document] = {}
    for _, owner, file_name, *_ in SEED:
        if file_name not in docs:
            docs[file_name] = Document(
                id=uuid.uuid4(), user_id=users[owner].id, file_name=file_name,
                file_path=f"k/{file_name}", file_size=1,
                mime_type="application/pdf", document_type=DocumentType.NOTES)
    db.add_all(docs.values())
    await db.flush()

    chunks = {key: ContentChunk(
        id=uuid.uuid4(), document_id=docs[f].id, chunk_index=idx, content=body,
        content_hash=hashlib.sha256(body.encode()).hexdigest(),
        token_count=len(body.split()))
        for key, _, f, idx, _, body in SEED}
    topic_owner = {"calculus": "A", "biology": "A", "empty": "A", "b_calculus": "B"}
    topics = {name: Topic(id=uuid.uuid4(), user_id=users[o].id, name=name)
              for name, o in topic_owner.items()}
    db.add_all([*chunks.values(), *topics.values()])
    await db.flush()
    db.add_all([TopicContentMapping(
        topic_id=topics[topic].id, chunk_id=chunks[key].id, confidence_score=0.9,
        mapping_method=MappingMethod.SEMANTIC)
        for key, *_, topic, _ in SEED])
    await db.flush()

    vectors = await embedder.embed_documents([body for *_, body in SEED])
    await env.store.upsert(
        [VectorRecord(chunks[key].id, vec) for (key, *_), vec in zip(SEED, vectors)],
        model_name=embedder.model_name)
    return Seeded({k: u.id for k, u in users.items()},
                  {k: c.id for k, c in chunks.items()},
                  {k: d.id for k, d in docs.items()},
                  {k: t.id for k, t in topics.items()})


@dataclass
class Harness:
    env: Env
    data: Seeded
    llm: StudyChatModel
    engine: RAGEngine
    clock: Clock
    opened: list[AsyncSession] = field(default_factory=list)

    @property
    def a(self) -> uuid.UUID:
        return self.data.users["A"]

    @property
    def b(self) -> uuid.UUID:
        return self.data.users["B"]

    def db_session(self) -> AsyncSession:
        """A new database session on the test's connection (and transaction)."""
        session = AsyncSession(bind=self.env.session.bind, expire_on_commit=False)
        self.opened.append(session)
        return session

    def service(self, *, separate_session: bool = False, **kwargs) -> Assistant:
        session = self.db_session() if separate_session else self.env.session
        return Assistant(session, self.engine, now=self.clock, **kwargs)


@pytest.fixture
async def harness(env):
    embedder = HashingEmbeddingModel()
    data = await _seed(env, embedder)
    llm = StudyChatModel()
    reranker = CrossEncoderReranker(
        model_name="fake-ce", model=KeywordCrossEncoder(favoured="derivative"))
    engine = RAGEngine(embedder, env.store, session=env.session,
                       reranker=reranker, llm=llm)
    h = Harness(env, data, llm, engine, Clock())
    try:
        yield h
    finally:
        for session in h.opened:
            await session.close()


# --------------------------------------------------------------------------- #
# Question answering with citations (Req 7.1, 7.2, 7.3)
# --------------------------------------------------------------------------- #


async def test_answer_combines_sources_found_by_the_full_retrieval_path(harness):
    h, d = harness, harness.data
    service = h.service()
    session = await service.start_session(h.a)

    answer = await service.ask_question(session.id, Q_DERIV, h.a)

    (call,) = h.llm.calls
    # Retrieval: hybrid fusion plus re-ranking over the user's own chunks only.
    assert call.files == {"calculus.pdf", "biology.pdf"}
    assert len(call.sources) == 5
    assert call.sources[1][1] == DERIV  # four "derivative" hits: ranked first
    assert call.sources[2][1] == CHAIN
    assert "[1] Source: calculus.pdf, section 3" in call.user
    assert call.system.startswith(ASSISTANT_SYSTEM_PROMPT)
    assert call.conversation is None  # first question: no history block

    # Answer: one sentence per source that shares a term with the question.
    assert answer.answer_available is True
    assert answer.question == Q_DERIV
    assert [c["chunk_id"] for c in answer.citations][:2] == [
        str(d.chunks["deriv"]), str(d.chunks["chain"])]
    assert {c["chunk_id"] for c in answer.citations} == d.ids("deriv", "chain", "parts")
    for marker in (c["marker"] for c in answer.citations):
        assert f"[{marker}]" in answer.answer
    assert answer.invalid_citations == []
    assert 0.0 < answer.confidence <= 1.0

    # Each citation points at the chunk that was given to the model as [marker].
    for c in answer.citations:
        assert call.sources[c["marker"]][1] == d.body_of(c["chunk_id"])
        assert c["file_name"] == "calculus.pdf"
        assert c["document_id"] == str(d.docs["calculus.pdf"])
        assert c["snippet"] == d.body_of(c["chunk_id"])
        assert 0.0 <= c["relevance_score"] <= 1.0
        assert c["metadata"]["document_type"] == "notes"
    first, second = answer.citations[:2]
    assert (first["chunk_index"], second["chunk_index"]) == (2, 0)
    assert first["relevance_score"] > second["relevance_score"]  # re-ranker order
    assert first["metadata"]["retrieval_method"] == "hybrid"
    assert second["metadata"]["retrieval_method"] == "hybrid"


async def test_other_users_chunks_are_never_retrieved(harness):
    h, d = harness, harness.data
    service = h.service()
    session = await service.start_session(h.a)

    answer = await service.ask_question(session.id, Q_DERIV, h.a)

    (call,) = h.llm.calls
    assert "b-notes.pdf" not in call.files
    assert all(body != OTHER for _, body in call.sources.values())
    assert str(d.chunks["other"]) not in {c["chunk_id"] for c in answer.citations}


# --------------------------------------------------------------------------- #
# Stored messages and their metadata (Req 7.6)
# --------------------------------------------------------------------------- #


async def test_exchange_is_stored_with_citations_and_metadata(harness):
    h, d = harness, harness.data
    session = await h.service().start_session(h.a)
    answer = await h.service().ask_question(session.id, Q_DERIV, h.a)

    # Read back through a separate database session.
    reader = h.service(separate_session=True)
    history = await reader.get_history(session.id, h.a)

    assert [m.role for m in history] == ["user", "assistant"]
    question, reply = history
    assert question.id == answer.question_message_id
    assert reply.id == answer.answer_message_id
    assert question.content == Q_DERIV and question.citations == []
    assert question.metadata == {}
    assert reply.content == answer.answer
    assert question.timestamp == answer.asked_at < reply.timestamp == answer.answered_at

    assert [{k: v for k, v in c.items() if k != "relevance_score"}
            for c in reply.citations] == [
        {k: v for k, v in c.items() if k != "relevance_score"}
        for c in answer.citations]
    assert [c["relevance_score"] for c in reply.citations] == pytest.approx(
        [c["relevance_score"] for c in answer.citations])

    (call,) = h.llm.calls
    assert set(reply.metadata) == {
        "confidence", "answer_available", "invalid_citations",
        "retrieved_chunk_ids", "topic_id"}
    assert reply.metadata["confidence"] == pytest.approx(answer.confidence)
    assert reply.metadata["answer_available"] is True
    assert reply.metadata["invalid_citations"] == []
    assert reply.metadata["topic_id"] is None
    # The retrieved chunks in the order they were numbered for the model.
    retrieved = reply.metadata["retrieved_chunk_ids"]
    assert len(retrieved) == len(call.sources) == 5
    assert retrieved[:2] == [str(d.chunks["deriv"]), str(d.chunks["chain"])]
    for c in reply.citations:
        assert retrieved[c["marker"] - 1] == c["chunk_id"]

    # Raw rows: enum role and JSON columns.
    rows = (await h.db_session().scalars(
        select(AssistantMessage).where(AssistantMessage.session_id == session.id)
        .order_by(AssistantMessage.timestamp))).all()
    assert [r.role for r in rows] == [MessageRole.USER, MessageRole.ASSISTANT]
    assert rows[0].citations is None
    assert rows[1].metadata_["retrieved_chunk_ids"] == retrieved


async def test_invalid_citation_marker_is_dropped_and_recorded(harness):
    h = harness
    h.llm.extra_marker = 9
    service = h.service()
    session = await service.start_session(h.a)

    answer = await service.ask_question(session.id, Q_DERIV, h.a)

    assert "[9]" not in answer.answer
    assert answer.invalid_citations == [9]
    assert answer.answer_available is True
    assert all(c["marker"] != 9 for c in answer.citations)
    reply = (await h.service(separate_session=True).get_history(session.id, h.a))[-1]
    assert reply.content == answer.answer and "[9]" not in reply.content
    assert reply.metadata["invalid_citations"] == [9]


# --------------------------------------------------------------------------- #
# Multi-turn conversation (Req 7.6)
# --------------------------------------------------------------------------- #


async def test_multi_turn_history_is_reloaded_from_the_database_each_turn(harness):
    h, d = harness, harness.data
    session = await h.service().start_session(h.a)

    # Every turn uses a service on a new database session.
    first = await h.service(separate_session=True).ask_question(session.id, Q_DERIV, h.a)
    second = await h.service(separate_session=True).ask_question(session.id, Q_PHOTO, h.a)
    q3 = "Can you show the chain rule again?"
    third = await h.service(separate_session=True).ask_question(session.id, q3, h.a)

    call1, call2, call3 = h.llm.calls
    assert call1.conversation is None

    # Turn 2 sees turn 1; markers of the earlier answer are not passed on.
    lines2 = call2.conversation.split("\n")
    assert lines2[0] == f"Student: {Q_DERIV}"
    assert lines2[1].startswith("Assistant: ") and len(lines2) == 2
    assert first.answer.split(" [")[0] in lines2[1]
    assert "[" not in call2.conversation

    # Turn 3 sees both exchanges, oldest first.
    lines3 = call3.conversation.split("\n")
    assert [line.split(":")[0] for line in lines3] == [
        "Student", "Assistant", "Student", "Assistant"]
    assert lines3[0] == f"Student: {Q_DERIV}" and lines3[2] == f"Student: {Q_PHOTO}"
    assert "[" not in call3.conversation

    # Each answer is grounded in sources retrieved for its own question.
    assert {c["chunk_id"] for c in second.citations} == d.ids("photo", "mito")
    # "chain" and "rule" appear in the chain rule and integration by parts chunks.
    assert {c["chunk_id"] for c in third.citations} == d.ids("chain", "parts")
    assert not {c["chunk_id"] for c in third.citations} & d.ids("photo", "mito")

    history = await h.service(separate_session=True).get_history(session.id, h.a)
    assert [m.role for m in history] == ["user", "assistant"] * 3
    assert [m.content for m in history[::2]] == [Q_DERIV, Q_PHOTO, q3]
    assert [m.content for m in history[1::2]] == [
        first.answer, second.answer, third.answer]
    stamps = [m.timestamp for m in history]
    assert stamps == sorted(stamps) and len(set(stamps)) == 6

    last_two = await h.service(separate_session=True).get_history(
        session.id, h.a, limit=2)
    assert [m.content for m in last_two] == [q3, third.answer]


async def test_history_is_kept_per_session(harness):
    h = harness
    service = h.service()
    one = await service.start_session(h.a)
    two = await service.start_session(h.a)

    await service.ask_question(one.id, Q_DERIV, h.a)
    await service.ask_question(two.id, Q_PHOTO, h.a)

    # The second session's first question carries nothing from the first one.
    assert h.llm.calls[1].conversation is None
    reader = h.service(separate_session=True)
    assert [m.content for m in await reader.get_history(one.id, h.a)][0] == Q_DERIV
    assert [m.content for m in await reader.get_history(two.id, h.a)][0] == Q_PHOTO
    assert len(await reader.get_history(one.id, h.a)) == 2


# --------------------------------------------------------------------------- #
# Topic-scoped sessions (Req 7.1)
# --------------------------------------------------------------------------- #


async def test_topic_scoped_session_only_retrieves_that_topics_chunks(harness):
    h, d = harness, harness.data
    service = h.service()
    biology = await service.start_session(h.a, d.topics["biology"])
    assert biology.topic_id == d.topics["biology"]

    answer = await service.ask_question(biology.id, Q_PHOTO, h.a)

    call = h.llm.calls[-1]
    assert call.files == {"biology.pdf"} and len(call.sources) == 2
    assert {c["chunk_id"] for c in answer.citations} == d.ids("photo", "mito")
    assert answer.answer_available is True
    reply = (await h.service(separate_session=True).get_history(biology.id, h.a))[-1]
    assert reply.metadata["topic_id"] == str(d.topics["biology"])
    assert set(reply.metadata["retrieved_chunk_ids"]) == d.ids("photo", "mito")


async def test_question_outside_the_sessions_topic_is_not_available(harness):
    h, d = harness, harness.data
    service = h.service()
    calculus = await service.start_session(h.a, d.topics["calculus"])
    unscoped = await service.start_session(h.a)

    scoped = await service.ask_question(calculus.id, Q_PHOTO, h.a)
    open_answer = await service.ask_question(unscoped.id, Q_PHOTO, h.a)

    # The model got only calculus chunks, none of which mention photosynthesis.
    scoped_call, open_call = h.llm.calls
    assert scoped_call.files == {"calculus.pdf"}
    assert scoped.answer == NOT_AVAILABLE_MESSAGE
    assert scoped.answer_available is False and scoped.citations == []
    # The same question without a topic finds the biology notes.
    assert "biology.pdf" in open_call.files
    assert open_answer.answer_available is True
    assert {c["chunk_id"] for c in open_answer.citations} == d.ids("photo", "mito")


async def test_session_cannot_be_started_on_another_users_topic(harness):
    h, d = harness, harness.data
    service = h.service()

    with pytest.raises(AssistantNotFoundError):
        await service.start_session(h.a, d.topics["b_calculus"])
    with pytest.raises(AssistantNotFoundError):
        await service.start_session(h.b, d.topics["calculus"])
    assert await service.list_sessions(h.a) == []
    assert await service.list_sessions(h.b) == []


# --------------------------------------------------------------------------- #
# "Not available" answers (Req 7.4)
# --------------------------------------------------------------------------- #


async def test_topic_without_content_answers_not_available_without_the_model(harness):
    h, d = harness, harness.data
    service = h.service()
    session = await service.start_session(h.a, d.topics["empty"])

    answer = await service.ask_question(session.id, Q_DERIV, h.a)

    assert h.llm.calls == []
    assert answer.answer == NOT_AVAILABLE_MESSAGE
    assert answer.answer_available is False
    assert answer.citations == [] and answer.confidence == 0.0
    reply = (await h.service(separate_session=True).get_history(session.id, h.a))[-1]
    assert reply.content == NOT_AVAILABLE_MESSAGE and reply.citations == []
    assert reply.metadata["answer_available"] is False
    assert reply.metadata["confidence"] == 0.0
    assert reply.metadata["retrieved_chunk_ids"] == []
    assert reply.metadata["topic_id"] == str(d.topics["empty"])


async def test_unrelated_question_is_not_available_and_session_stays_usable(harness):
    h, d = harness, harness.data
    service = h.service()
    session = await service.start_session(h.a)

    unrelated = await service.ask_question(session.id, Q_UNRELATED, h.a)

    # Retrieval still returned the closest chunks; the model found no answer.
    (call,) = h.llm.calls
    assert len(call.sources) == 5 and call.cited == []
    assert unrelated.answer == NOT_AVAILABLE_MESSAGE
    assert unrelated.answer_available is False
    assert unrelated.citations == [] and unrelated.confidence == 0.0
    stored = (await h.service(separate_session=True).get_history(session.id, h.a))[-1]
    assert stored.metadata["answer_available"] is False
    assert len(stored.metadata["retrieved_chunk_ids"]) == 5

    # It is a normal answer: the pair is in the history and the chat goes on.
    follow_up = await service.ask_question(session.id, Q_PHOTO, h.a)
    assert follow_up.answer_available is True
    assert {c["chunk_id"] for c in follow_up.citations} == d.ids("photo", "mito")
    lines = h.llm.calls[1].conversation.split("\n")
    assert lines == [f"Student: {Q_UNRELATED}", f"Assistant: {NOT_AVAILABLE_MESSAGE}"]
    history = await h.service(separate_session=True).get_history(session.id, h.a)
    assert len(history) == 4


# --------------------------------------------------------------------------- #
# Ownership isolation between users
# --------------------------------------------------------------------------- #


async def test_users_get_answers_from_their_own_materials_only(harness):
    h, d = harness, harness.data
    service = h.service()
    a_session = await service.start_session(h.a)
    b_session = await service.start_session(h.b)

    a_answer = await service.ask_question(a_session.id, Q_DERIV, h.a)
    b_answer = await service.ask_question(b_session.id, Q_DERIV, h.b)

    a_call, b_call = h.llm.calls
    assert b_call.files == {"b-notes.pdf"} and len(b_call.sources) == 1
    assert b_call.sources[1][1] == OTHER
    assert {c["chunk_id"] for c in b_answer.citations} == d.ids("other")
    assert b_answer.citations[0]["document_id"] == str(d.docs["b-notes.pdf"])
    assert "b-notes.pdf" not in a_call.files
    assert d.ids("other").isdisjoint({c["chunk_id"] for c in a_answer.citations})

    reply = (await h.service(separate_session=True).get_history(b_session.id, h.b))[-1]
    assert reply.metadata["retrieved_chunk_ids"] == [str(d.chunks["other"])]


async def test_sessions_of_one_user_are_invisible_to_another(harness):
    h = harness
    service = h.service()
    session = await service.start_session(h.a)
    await service.ask_question(session.id, Q_DERIV, h.a)
    calls_before = len(h.llm.calls)

    other = h.service(separate_session=True)
    with pytest.raises(AssistantNotFoundError):
        await other.get_history(session.id, h.b)
    with pytest.raises(AssistantNotFoundError):
        await other.ask_question(session.id, Q_DERIV, h.b)
    with pytest.raises(AssistantNotFoundError):
        await other.end_session(session.id, h.b)
    assert await other.list_sessions(h.b) == []

    # Nothing happened: no model call, no new messages, session still open.
    assert len(h.llm.calls) == calls_before
    check = h.service(separate_session=True)
    assert len(await check.get_history(session.id, h.a)) == 2
    assert [s.is_active for s in await check.list_sessions(h.a)] == [True]
    rows = (await h.db_session().scalars(
        select(AssistantMessage).where(AssistantMessage.session_id == session.id))).all()
    assert len(rows) == 2


# --------------------------------------------------------------------------- #
# Session management
# --------------------------------------------------------------------------- #


async def test_sessions_are_listed_newest_first_with_topic_filter(harness):
    h, d = harness, harness.data
    service = h.service()
    first = await service.start_session(h.a)
    second = await service.start_session(h.a, d.topics["biology"])
    third = await service.start_session(h.a, d.topics["calculus"])
    await service.start_session(h.b)

    reader = h.service(separate_session=True)
    listed = await reader.list_sessions(h.a)
    assert [s.id for s in listed] == [third.id, second.id, first.id]
    assert [s.topic_id for s in listed] == [
        d.topics["calculus"], d.topics["biology"], None]
    assert all(s.user_id == h.a and s.ended_at is None for s in listed)
    assert [s.id for s in await reader.list_sessions(h.a, d.topics["biology"])] == [second.id]
    assert len(await reader.list_sessions(h.b)) == 1

    row = await h.db_session().get(AssistantSession, second.id)
    assert (row.user_id, row.topic_id, row.started_at) == (
        h.a, d.topics["biology"], second.started_at)


async def test_ended_session_keeps_its_history_but_accepts_no_questions(harness):
    h = harness
    service = h.service()
    session = await service.start_session(h.a)
    await service.ask_question(session.id, Q_DERIV, h.a)

    ended = await h.service(separate_session=True).end_session(session.id, h.a)
    assert ended.ended_at is not None and ended.is_active is False

    reader = h.service(separate_session=True)
    (stored,) = await reader.list_sessions(h.a)
    assert stored.ended_at == ended.ended_at and stored.is_active is False

    calls_before = len(h.llm.calls)
    with pytest.raises(AssistantSessionEndedError):
        await h.service(separate_session=True).ask_question(session.id, Q_PHOTO, h.a)
    assert len(h.llm.calls) == calls_before
    assert len(await reader.get_history(session.id, h.a)) == 2

    # Ending again changes nothing.
    again = await reader.end_session(session.id, h.a)
    assert again.ended_at == ended.ended_at

    # A new session works as usual.
    fresh = await service.start_session(h.a)
    assert (await service.ask_question(fresh.id, Q_PHOTO, h.a)).answer_available is True
    assert h.llm.calls[-1].conversation is None
