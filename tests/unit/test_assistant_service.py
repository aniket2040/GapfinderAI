"""Tests for the Assistant service (task 20.2, Req 7.1-7.5, 7.6 via stored messages).

In-memory SQLite with copies of the real tables. The RAG engine is the real
``RAGEngine`` generation over scripted retrieval and a scripted chat model
(see ``test_assistant_workflow``). A second session from the same factory
checks what was committed.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.assistant_service import (
    MAX_QUESTION_CHARS,
    MSG_INTERNAL,
    MSG_SESSION_ENDED,
    Assistant,
    AssistantNotFoundError,
    AssistantSessionEndedError,
    AssistantUnavailableError,
    IAssistant,
    InvalidAssistantRequestError,
)
from backend.ai.prompts.rag_prompts import NOT_AVAILABLE_MESSAGE
from backend.ai.workflows.assistant_workflow import MSG_GENERATION_FAILED, MSG_RETRIEVAL_FAILED
from backend.database.base import Base
from backend.models.assistant import AssistantMessage, AssistantSession, MessageRole
from backend.models.topic import Topic
from backend.models.user import User
from tests.unit.test_assistant_workflow import ScriptedEngine
from tests.unit.test_attempt_service import make_user
from tests.unit.test_evaluation_strategies import FakeChatModel, make_chunk

TABLES = ("users", "documents", "topics", "assistant_sessions", "assistant_messages")


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


@pytest_asyncio.fixture
async def factory() -> AsyncIterator[async_sessionmaker]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


@pytest_asyncio.fixture
async def session(factory) -> AsyncIterator[AsyncSession]:
    async with factory() as s:
        yield s


@pytest_asyncio.fixture
async def user(session) -> User:
    u = make_user()
    session.add(u)
    await session.commit()
    return u


@pytest_asyncio.fixture
async def topic(session, user) -> Topic:
    t = Topic(id=uuid.uuid4(), user_id=user.id, name="Cells", importance=1.0,
              hierarchy_level=1, metadata_={})
    session.add(t)
    await session.commit()
    return t


class Clock:
    """Advances one second per call so stored messages have distinct times."""

    def __init__(self) -> None:
        self.now = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def make_assistant(session, engine, sleeps=None, **kwargs) -> Assistant:
    return Assistant(session, engine, now=Clock(), sleep=sleeps or Sleeps(), **kwargs)


async def stored_messages(factory, session_id) -> list[AssistantMessage]:
    async with factory() as other:
        rows = await other.scalars(
            select(AssistantMessage).where(AssistantMessage.session_id == session_id)
            .order_by(AssistantMessage.timestamp)
        )
        return list(rows.all())


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #


def test_assistant_implements_the_interface():
    assert issubclass(Assistant, IAssistant)


@pytest.mark.asyncio
async def test_start_session_stores_a_session_for_the_topic(factory, session, user, topic):
    assistant = make_assistant(session, ScriptedEngine([], FakeChatModel()))

    info = await assistant.start_session(str(user.id), str(topic.id))

    assert info.user_id == user.id and info.topic_id == topic.id and info.is_active
    async with factory() as other:
        row = await other.get(AssistantSession, info.id)
    assert row is not None and row.topic_id == topic.id


@pytest.mark.asyncio
async def test_start_session_rejects_foreign_or_unknown_topic_and_bad_ids(session, user, topic):
    assistant = make_assistant(session, ScriptedEngine([], FakeChatModel()))
    other_user = make_user()
    session.add(other_user)
    await session.commit()

    with pytest.raises(AssistantNotFoundError):
        await assistant.start_session(other_user.id, topic.id)
    with pytest.raises(AssistantNotFoundError):
        await assistant.start_session(user.id, uuid.uuid4())
    with pytest.raises(InvalidAssistantRequestError):
        await assistant.start_session("nope")
    with pytest.raises(InvalidAssistantRequestError):
        await assistant.start_session(user.id, "nope")


@pytest.mark.asyncio
async def test_list_sessions_newest_first_and_topic_filter(session, user, topic):
    assistant = make_assistant(session, ScriptedEngine([], FakeChatModel()))
    first = await assistant.start_session(user.id)
    second = await assistant.start_session(user.id, topic.id)

    assert [s.id for s in await assistant.list_sessions(user.id)] == [second.id, first.id]
    assert [s.id for s in await assistant.list_sessions(user.id, topic.id)] == [second.id]
    assert await assistant.list_sessions(uuid.uuid4()) == []
    with pytest.raises(InvalidAssistantRequestError):
        await assistant.list_sessions(user.id, limit=0)


@pytest.mark.asyncio
async def test_end_session_blocks_further_questions(factory, session, user):
    llm = FakeChatModel()
    assistant = make_assistant(session, ScriptedEngine([make_chunk("x")], llm))
    info = await assistant.start_session(user.id)

    ended = await assistant.end_session(info.id, user.id)
    again = await assistant.end_session(info.id, user.id)

    assert not ended.is_active and not again.is_active
    assert again.ended_at.replace(tzinfo=None) == ended.ended_at.replace(tzinfo=None)
    with pytest.raises(AssistantSessionEndedError) as excinfo:
        await assistant.ask_question(info.id, "What is a ribosome?", user.id)
    assert excinfo.value.user_message == MSG_SESSION_ENDED
    assert llm.calls == [] and await stored_messages(factory, info.id) == []


# --------------------------------------------------------------------------- #
# ask_question
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_ask_question_answers_with_citations_and_stores_both_messages(
    factory, session, user, topic
):
    chunks = [make_chunk("Ribosomes make proteins.", 0), make_chunk("Ribosomes read mRNA.", 1)]
    llm = FakeChatModel("Ribosomes make proteins [1] by reading mRNA [2]. Bogus [9].")
    engine = ScriptedEngine(chunks, llm)
    assistant = make_assistant(session, engine, top_k=4)
    info = await assistant.start_session(user.id, topic.id)

    result = await assistant.ask_question(info.id, "  What do ribosomes do?  ", user.id)

    # Retrieval is scoped to the user and the session's topic (Req 7.1)
    assert engine.calls == [{"query": "What do ribosomes do?", "user_id": user.id,
                             "topic_filter": [topic.id], "top_k": 4}]
    # Both sources are combined and cited (Req 7.2, 7.3)
    assert result.answer == "Ribosomes make proteins [1] by reading mRNA [2]. Bogus."
    assert [c["chunk_id"] for c in result.citations] == [str(c.chunk_id) for c in chunks]
    assert result.invalid_citations == [9]
    assert result.answer_available is True and 0.0 < result.confidence <= 1.0

    # The question and the answer are stored as a pair (Req 7.6)
    question_row, answer_row = await stored_messages(factory, info.id)
    assert (question_row.role, question_row.content) == (MessageRole.USER, "What do ribosomes do?")
    assert question_row.id == result.question_message_id
    assert answer_row.role == MessageRole.ASSISTANT and answer_row.id == result.answer_message_id
    assert answer_row.content == result.answer
    assert answer_row.citations == result.citations
    assert answer_row.timestamp > question_row.timestamp
    assert answer_row.metadata_["answer_available"] is True
    assert answer_row.metadata_["topic_id"] == str(topic.id)
    assert answer_row.metadata_["retrieved_chunk_ids"] == [str(c.chunk_id) for c in chunks]


@pytest.mark.asyncio
async def test_follow_up_question_gets_the_earlier_messages(factory, session, user):
    llm = FakeChatModel("Protein factories [1].", "They fold them too [1].")
    assistant = make_assistant(session, ScriptedEngine([make_chunk("Ribosomes.")], llm))
    info = await assistant.start_session(user.id)

    await assistant.ask_question(info.id, "What are ribosomes?", user.id)
    await assistant.ask_question(info.id, "And what else do they do?", user.id)

    first_system = llm.calls[0][0].content
    second_system = llm.calls[1][0].content
    assert "<conversation>" not in first_system
    assert "Student: What are ribosomes?" in second_system
    assert "Assistant: Protein factories." in second_system  # old marker removed
    assert "And what else do they do?" in llm.calls[1][1].content
    assert len(await stored_messages(factory, info.id)) == 4


@pytest.mark.asyncio
async def test_history_limit_caps_the_messages_given_to_the_model(session, user):
    llm = FakeChatModel("A1 [1].", "A2 [1].", "A3 [1].")
    assistant = make_assistant(
        session, ScriptedEngine([make_chunk("Ribosomes.")], llm), history_limit=2
    )
    info = await assistant.start_session(user.id)
    for question in ("Question one?", "Question two?", "Question three?"):
        await assistant.ask_question(info.id, question, user.id)

    third_system = llm.calls[2][0].content
    assert "Question one?" not in third_system and "A1" not in third_system
    assert "Student: Question two?" in third_system and "Assistant: A2." in third_system


@pytest.mark.asyncio
async def test_information_not_available_is_a_normal_answer(factory, session, user):
    llm = FakeChatModel()
    assistant = make_assistant(session, ScriptedEngine([], llm))
    info = await assistant.start_session(user.id)

    result = await assistant.ask_question(info.id, "Who won the 1966 World Cup?", user.id)

    assert result.answer == NOT_AVAILABLE_MESSAGE
    assert result.answer_available is False
    assert result.citations == [] and result.confidence == 0.0
    assert llm.calls == []  # nothing retrieved, so the model is not called (Req 7.4)
    _, answer_row = await stored_messages(factory, info.id)
    assert answer_row.content == NOT_AVAILABLE_MESSAGE
    assert answer_row.metadata_["answer_available"] is False


@pytest.mark.asyncio
async def test_model_saying_not_available_is_marked_unavailable(session, user):
    llm = FakeChatModel(NOT_AVAILABLE_MESSAGE)
    assistant = make_assistant(session, ScriptedEngine([make_chunk("Unrelated.")], llm))
    info = await assistant.start_session(user.id)

    result = await assistant.ask_question(info.id, "What is dark matter?", user.id)

    assert result.answer_available is False and result.citations == []


@pytest.mark.asyncio
async def test_invalid_requests_store_nothing(factory, session, user):
    llm = FakeChatModel()
    assistant = make_assistant(session, ScriptedEngine([make_chunk("x")], llm))
    info = await assistant.start_session(user.id)

    for question in ("", "   ", None, "q" * (MAX_QUESTION_CHARS + 1)):
        with pytest.raises(InvalidAssistantRequestError):
            await assistant.ask_question(info.id, question, user.id)
    with pytest.raises(InvalidAssistantRequestError):
        await assistant.ask_question("not-a-uuid", "Q?", user.id)
    with pytest.raises(InvalidAssistantRequestError):
        await assistant.ask_question(info.id, "Q?", "not-a-uuid")

    assert llm.calls == [] and await stored_messages(factory, info.id) == []


@pytest.mark.asyncio
async def test_other_users_and_unknown_sessions_are_not_found(session, user):
    llm = FakeChatModel()
    assistant = make_assistant(session, ScriptedEngine([make_chunk("x")], llm))
    info = await assistant.start_session(user.id)

    with pytest.raises(AssistantNotFoundError):
        await assistant.ask_question(info.id, "Q?", uuid.uuid4())
    with pytest.raises(AssistantNotFoundError):
        await assistant.ask_question(uuid.uuid4(), "Q?", user.id)
    with pytest.raises(AssistantNotFoundError):
        await assistant.get_history(info.id, uuid.uuid4())
    with pytest.raises(AssistantNotFoundError):
        await assistant.end_session(info.id, uuid.uuid4())
    assert llm.calls == []


@pytest.mark.asyncio
async def test_retrieval_failure_is_retried_then_raised_without_storing(factory, session, user):
    sleeps = Sleeps()
    engine = ScriptedEngine([make_chunk("x")], FakeChatModel(), fail_retrieval=True)
    assistant = make_assistant(session, engine, sleeps, max_attempts=3, retry_base_delay=0.5)
    info = await assistant.start_session(user.id)

    with pytest.raises(AssistantUnavailableError) as excinfo:
        await assistant.ask_question(info.id, "What do ribosomes do?", user.id)

    assert excinfo.value.user_message == MSG_RETRIEVAL_FAILED and excinfo.value.retryable
    assert len(engine.calls) == 3 and sleeps.delays == [0.5, 1.0]
    assert await stored_messages(factory, info.id) == []


@pytest.mark.asyncio
async def test_generation_failure_is_retried_and_then_succeeds(factory, session, user):
    sleeps = Sleeps()
    llm = FakeChatModel(RuntimeError("provider key abc"), "Ribosomes make proteins [1].")
    assistant = make_assistant(session, ScriptedEngine([make_chunk("Ribosomes.")], llm), sleeps)
    info = await assistant.start_session(user.id)

    result = await assistant.ask_question(info.id, "What do ribosomes do?", user.id)

    assert result.answer == "Ribosomes make proteins [1]." and sleeps.delays == [0.5]
    assert len(await stored_messages(factory, info.id)) == 2  # one pair, not two


@pytest.mark.asyncio
async def test_generation_failure_message_hides_provider_details(session, user):
    llm = FakeChatModel(*[RuntimeError("provider key abc") for _ in range(3)])
    assistant = make_assistant(session, ScriptedEngine([make_chunk("x")], llm))
    info = await assistant.start_session(user.id)

    with pytest.raises(AssistantUnavailableError) as excinfo:
        await assistant.ask_question(info.id, "Q?", user.id)

    assert excinfo.value.user_message == MSG_GENERATION_FAILED
    assert "abc" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_unexpected_exception_becomes_a_generic_error(factory, session, user):
    class ExplodingEngine(ScriptedEngine):
        async def retrieve(self, query, user_id, topic_filter=None, top_k=5):
            raise KeyError("db password")

    sleeps = Sleeps()
    assistant = make_assistant(session, ExplodingEngine([], FakeChatModel()), sleeps)
    info = await assistant.start_session(user.id)

    # The workflow node does not catch KeyError, so the service must
    with pytest.raises(AssistantUnavailableError) as excinfo:
        await assistant.ask_question(info.id, "Q?", user.id)

    assert excinfo.value.user_message == MSG_INTERNAL and "password" not in str(excinfo.value)
    assert len(sleeps.delays) == 2
    assert await stored_messages(factory, info.id) == []


# --------------------------------------------------------------------------- #
# get_history
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_get_history_returns_messages_oldest_first_with_limit(session, user):
    llm = FakeChatModel("First answer [1].", "Second answer [1].")
    assistant = make_assistant(session, ScriptedEngine([make_chunk("Ribosomes.")], llm))
    info = await assistant.start_session(user.id)
    await assistant.ask_question(info.id, "First?", user.id)
    await assistant.ask_question(info.id, "Second?", user.id)

    history = await assistant.get_history(info.id, user.id)
    last_two = await assistant.get_history(info.id, user.id, limit=2)

    assert [(m.role, m.content) for m in history] == [
        ("user", "First?"), ("assistant", "First answer [1]."),
        ("user", "Second?"), ("assistant", "Second answer [1]."),
    ]
    assert history[1].citations and history[0].citations == []
    assert [m.id for m in last_two] == [m.id for m in history[2:]]
    with pytest.raises(InvalidAssistantRequestError):
        await assistant.get_history(info.id, user.id, limit=0)


@pytest.mark.asyncio
async def test_failed_question_leaves_history_unchanged(factory, session, user):
    llm = FakeChatModel("Fine [1].", *[RuntimeError("x") for _ in range(3)])
    assistant = make_assistant(session, ScriptedEngine([make_chunk("Ribosomes.")], llm))
    user_id = user.id  # the rollback after the failure expires ``user``
    info = await assistant.start_session(user_id)
    await assistant.ask_question(info.id, "Works?", user_id)
    with pytest.raises(AssistantUnavailableError):
        await assistant.ask_question(info.id, "Fails?", user_id)

    async with factory() as other:
        count = await other.scalar(select(func.count()).select_from(AssistantMessage))
    assert count == 2
    assert [m.content for m in await assistant.get_history(info.id, user_id)] == [
        "Works?", "Fine [1].",
    ]
