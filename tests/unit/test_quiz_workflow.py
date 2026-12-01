"""Tests for the quiz generation workflow planning nodes (task 11.2).

Requirements: 3.1, 3.4, 10.1.
"""

from __future__ import annotations

import itertools
import json
import random
import uuid
from collections import Counter
from typing import Any, AsyncIterator, Optional, Sequence

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy import MetaData
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.prompts.question_prompts import (
    MCQ_SYSTEM_PROMPT,
    SHORT_ANSWER_SYSTEM_PROMPT,
    TRUE_FALSE_SYSTEM_PROMPT,
)
from backend.ai.question_generator import QuizConfiguration
from backend.ai.retrieval.types import RetrievedChunk
from backend.ai.workflows import quiz_workflow as wf
from backend.ai.workflows.quiz_workflow import (
    MSG_INVALID_CONFIG,
    MSG_NO_CONTENT,
    MSG_NO_TOPIC_CONTENT,
    MSG_TOPICS_NOT_FOUND,
    REASON_NO_CONTENT,
    REASON_RETRIEVAL_FAILED,
    QuizWorkflowConfig,
    QuizWorkflowDeps,
    allocate_topic_counts,
    build_quiz_generation_workflow,
    interleave,
    largest_remainder,
    plan_question_slots,
    run_quiz_generation,
    select_slot_chunks,
)
from backend.database.base import Base
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.quiz import DifficultyLevel, QuestionType
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.models.user import User, UserRole

E, M, H = DifficultyLevel.EASY, DifficultyLevel.MEDIUM, DifficultyLevel.HARD
MCQ, SA, TF = QuestionType.MULTIPLE_CHOICE, QuestionType.SHORT_ANSWER, QuestionType.TRUE_FALSE


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in ("users", "documents", "content_chunks", "topics", "topic_content_mappings",
                 "questions", "quizzes"):
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


# --------------------------------------------------------------------- #
# Fake RAG engine
# --------------------------------------------------------------------- #
LONG = "x" * 100


def _chunk(score: float, content: str = LONG, topic: Optional[uuid.UUID] = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        score=score,
        topic_ids=(topic,) if topic else (),
    )


class FakeRAG:
    """Returns scripted chunks per topic and records calls."""

    def __init__(self, chunks: dict[uuid.UUID, list[RetrievedChunk]] | None = None,
                 fail: set[uuid.UUID] | None = None):
        self.chunks = chunks or {}
        self.fail = fail or set()
        self.calls: list[dict] = []

    async def retrieve(self, query, user_id, topic_filter=None, top_k=5):
        self.calls.append({"query": query, "user_id": user_id,
                           "topic_filter": list(topic_filter or []), "top_k": top_k})
        topic_id = topic_filter[0]
        if topic_id in self.fail:
            raise RuntimeError("vector store down")
        return list(self.chunks.get(topic_id, []))[:top_k]


# --------------------------------------------------------------------- #
# Scripted chat model
# --------------------------------------------------------------------- #
_STEM_COUNTER = itertools.count(1)
_TYPE_BY_PROMPT = {
    MCQ_SYSTEM_PROMPT: MCQ,
    SHORT_ANSWER_SYSTEM_PROMPT: SA,
    TRUE_FALSE_SYSTEM_PROMPT: TF,
}


def good_reply(question_type: QuestionType, n: int) -> dict:
    """A valid reply for ``question_type`` with a stem unique to ``n``."""
    if question_type == MCQ:
        return {"question_text": f"Which process is described as concept number {n}?",
                "options": {"A": "Photosynthesis", "B": "Respiration",
                            "C": "Fermentation", "D": "Transpiration"},
                "correct_answer": "B", "explanation": "Stated in the notes [1].",
                "citations": [1]}
    if question_type == SA:
        return {"question_text": f"Explain why concept number {n} matters.",
                "model_answer": "It releases energy for the cell.",
                "key_points": [{"point": "releases energy", "weight": 1.0}],
                "explanation": "The notes say so [1].", "citations": [1]}
    return {"statement": f"Concept number {n} happens in the mitochondria.",
            "correct_answer": True, "correction": None,
            "explanation": "The notes say so [1].", "citations": [1]}


class ScriptedChatModel:
    """Answers by question type, read from the system prompt.

    ``scripts[type]`` is a queue of replies (dict, str or Exception) used
    before falling back to a valid reply with a unique stem.
    """

    def __init__(self, scripts: dict[QuestionType, list[Any]] | None = None):
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.calls: list[QuestionType] = []

    async def ainvoke(self, input: Sequence[BaseMessage], **kwargs: Any) -> Any:
        question_type = _TYPE_BY_PROMPT[input[0].content]
        self.calls.append(question_type)
        queue = self.scripts.get(question_type) or []
        reply = queue.pop(0) if queue else good_reply(question_type, next(_STEM_COUNTER))
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        return AIMessage(content=reply)


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


def _user() -> User:
    return User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@example.com",
                password_hash="x", full_name="Student", role=UserRole.STUDENT)


@pytest_asyncio.fixture
async def world(session):
    """Topics A (importance 1.0, 2 chunks), B (0.5, 1 chunk), C (no content)."""
    user = _user()
    notes = Document(id=uuid.uuid4(), user_id=user.id, file_name="n.txt",
                     file_path="n.txt", file_size=1, mime_type="text/plain",
                     document_type=DocumentType.NOTES,
                     upload_status=UploadStatus.COMPLETED, metadata_={})
    topics = {
        name: Topic(id=uuid.uuid4(), user_id=user.id, name=name, importance=imp,
                    full_path=f"Bio > {name}", description=f"About {name}", metadata_={})
        for name, imp in (("A", 1.0), ("B", 0.5), ("C", 1.0))
    }
    chunks = [
        ContentChunk(id=uuid.uuid4(), document_id=notes.id, chunk_index=i,
                     content=LONG, content_hash=f"{i:064d}", token_count=5, metadata_={})
        for i in range(3)
    ]
    mappings = [
        TopicContentMapping(topic_id=topics[t].id, chunk_id=chunks[i].id,
                            confidence_score=0.9, mapping_method=MappingMethod.SEMANTIC)
        for t, i in (("A", 0), ("A", 1), ("B", 2))
    ]
    session.add_all([user, notes, *topics.values(), *chunks])
    await session.flush()
    session.add_all(mappings)
    await session.commit()
    return {"user": user, "topics": topics}


def _config(world, names=("A", "B"), **kw) -> dict:
    return {"topic_ids": [str(world["topics"][n].id) for n in names],
            "question_count": kw.pop("question_count", 6), **kw}


def _rag(world, per_topic: int = 6) -> FakeRAG:
    return FakeRAG({t.id: [_chunk(1 - i / 10, topic=t.id) for i in range(per_topic)]
                    for t in world["topics"].values()})


# --------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------- #
def test_largest_remainder_examples():
    assert largest_remainder([0.6, 0.3, 0.1], 10) == [6, 3, 1]
    assert largest_remainder([0.6, 0.3, 0.1], 7) == [4, 2, 1]  # 4.2, 2.1, 0.7
    assert largest_remainder([1, 1, 1], 4) == [2, 1, 1]  # tie -> earlier index
    assert largest_remainder([0, 0], 3) == [2, 1]  # all-zero -> even
    assert largest_remainder([], 0) == []


def test_allocate_topic_counts_gives_each_topic_one_when_possible():
    assert allocate_topic_counts([1.0, 0.01, 0.01], 5) == [3, 1, 1]
    assert allocate_topic_counts([1.0, 1.0], 6) == [3, 3]
    # Fewer questions than topics: the heaviest topics win
    assert allocate_topic_counts([0.2, 0.9, 0.5], 2) == [0, 1, 1]


def test_interleave_spreads_labels():
    assert interleave([2, 1]) == [0, 1, 0]
    assert Counter(interleave([3, 0, 2])) == Counter({0: 3, 2: 2})


# Number of seeded random cases for the allocation invariant loop. The first
# 25 cases include all-zero weights, mixed zero weights and total < topics.
N_RANDOM_CASES = 25


def test_allocation_invariants_over_random_inputs():
    rng = random.Random(1234)
    for _ in range(N_RANDOM_CASES):
        n = rng.randint(1, 6)
        weights = [rng.choice([0.0, rng.random()]) for _ in range(n)]
        total = rng.randint(1, 40)
        counts = allocate_topic_counts(weights, total)
        assert sum(counts) == total
        assert all(c >= 0 for c in counts)
        if total >= n:
            assert all(c >= 1 for c in counts)
        else:
            assert counts.count(1) == total and set(counts) <= {0, 1}

        raw = [rng.random() for _ in range(3)]
        dist = dict(zip((E, M, H), (w / sum(raw) for w in raw)))
        types = {MCQ: 0.6, SA: 0.3, TF: 0.1}
        ids = [uuid.uuid4() for _ in range(n)]
        slots = plan_question_slots(ids, weights, total, dist, types)
        assert [s.index for s in slots] == list(range(total))
        assert Counter(s.topic_id for s in slots) == Counter(
            {i: c for i, c in zip(ids, counts) if c}
        )
        expected_diff = largest_remainder([dist[E], dist[M], dist[H]], total)
        got = Counter(s.difficulty for s in slots)
        assert [got[E], got[M], got[H]] == expected_diff
        # Deterministic
        assert plan_question_slots(ids, weights, total, dist, types) == slots


def test_plan_question_slots_exact_type_totals():
    ids = [uuid.uuid4(), uuid.uuid4()]
    slots = plan_question_slots(ids, [1.0, 1.0], 10, {M: 1.0}, {MCQ: 0.6, SA: 0.3, TF: 0.1})
    assert Counter(s.question_type for s in slots) == {MCQ: 6, SA: 3, TF: 1}
    # Each topic gets more than one question type
    for tid in ids:
        assert len({s.question_type for s in slots if s.topic_id == tid}) > 1


def test_select_slot_chunks_rotates_and_filters():
    best, mid, low = _chunk(0.9), _chunk(0.5), _chunk(0.1)
    short = _chunk(0.99, content="tiny")
    picks = select_slot_chunks([low, short, best, mid], 3, per_slot=1, min_chars=80)
    assert picks == [[best], [mid], [low]]  # short chunk dropped, ranked by score
    picks = select_slot_chunks([best, mid], 2, per_slot=2, min_chars=80)
    assert picks == [[best, mid], [best, mid]]  # wraps when not enough
    # Only short chunks left: they are used rather than nothing
    assert select_slot_chunks([short], 1, per_slot=3, min_chars=80) == [[short]]
    assert select_slot_chunks([_chunk(0.5, content="  ")], 2, per_slot=3, min_chars=0) == [[], []]


def test_workflow_config_validation():
    with pytest.raises(ValueError):
        QuizWorkflowConfig(chunks_per_question=0)
    with pytest.raises(ValueError):
        QuizWorkflowConfig(min_top_k=10, max_top_k=5)


# --------------------------------------------------------------------- #
# Workflow with the database and fake RAG
# --------------------------------------------------------------------- #
async def test_plans_slots_proportionally_and_retrieves_per_topic(session, world):
    rag = _rag(world)
    deps = QuizWorkflowDeps(session, rag, llm=ScriptedChatModel())
    state = await run_quiz_generation(
        {"user_id": str(world["user"].id), "request": _config(world, ("A", "B", "C"))}, deps
    )

    assert state.get("error") is None
    a, b, c = (world["topics"][n].id for n in "ABC")
    # C has no mapped content and is skipped with a warning
    assert [s.topic_id for s in state["skipped_topics"]] == [c]
    assert any("'C'" in w for w in state["warnings"])
    # Importance 1.0 vs 0.5 -> 4 and 2 of 6 questions (Req 3.4)
    assert Counter(s.topic_id for s in state["slots"]) == {a: 4, b: 2}
    # One RAG call per topic, filtered to that topic, user scoped (Req 3.1)
    assert [call["topic_filter"] for call in rag.calls] == [[a], [b]]
    assert all(call["user_id"] == world["user"].id for call in rag.calls)
    assert rag.calls[0]["query"] == "Bio > A: About A"
    assert rag.calls[0]["top_k"] == 12  # 4 slots * 3 chunks
    # Every slot has content from its own topic; slots of A use different chunks
    assert set(state["slot_content"]) == {s.index for s in state["slots"]}
    for slot in state["slots"]:
        assert all(ch.topic_ids == (slot.topic_id,) for ch in state["slot_content"][slot.index])
    a_slots = [s.index for s in state["slots"] if s.topic_id == a]
    first_picks = {state["slot_content"][i][0].chunk_id for i in a_slots}
    assert len(first_picks) > 1
    assert state["unfillable_slots"] == []


async def test_even_coverage_ignores_importance(session, world):
    state = await run_quiz_generation(
        {"user_id": world["user"].id,
         "request": _config(world, proportional_coverage=False)},
        QuizWorkflowDeps(session, _rag(world)),
    )
    assert sorted(Counter(s.topic_id for s in state["slots"]).values()) == [3, 3]


async def test_topic_of_another_user_is_rejected(session, world):
    other = _user()
    session.add(other)
    await session.commit()
    rag = _rag(world)
    state = await run_quiz_generation(
        {"user_id": other.id, "request": _config(world)}, QuizWorkflowDeps(session, rag)
    )
    assert state["error"] == MSG_TOPICS_NOT_FOUND
    assert rag.calls == []


@pytest.mark.parametrize(
    "config",
    [
        None,
        {"topic_ids": [], "question_count": 3},
        {"topic_ids": ["not-a-uuid"], "question_count": 3},
        {"topic_ids": [str(uuid.uuid4())], "question_count": 0},
        {"topic_ids": [str(uuid.uuid4())], "question_count": 3,
         "difficulty_distribution": {"easy": 0.5}},
        {"topic_ids": [str(uuid.uuid4())], "question_count": 3, "unknown": 1},
        {"topic_ids": [str(uuid.uuid4())], "question_count": 1000},
    ],
)
async def test_invalid_config_sets_error(session, world, config):
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": config},
        QuizWorkflowDeps(session, FakeRAG()),
    )
    assert state["error"].startswith(MSG_INVALID_CONFIG)


async def test_accepts_quiz_configuration_and_dedupes_topics(session, world):
    a = str(world["topics"]["A"].id)
    config = QuizConfiguration(topic_ids=[a, a.upper()], question_count=2,
                               difficulty_distribution={"easy": 0.5, "hard": 0.5})
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": config},
        QuizWorkflowDeps(session, _rag(world), llm=ScriptedChatModel()),
    )
    assert state.get("error") is None
    assert state["topic_ids"] == [world["topics"]["A"].id]
    assert sorted(s.difficulty.value for s in state["slots"]) == ["easy", "hard"]


async def test_only_topics_without_content_is_an_error(session, world):
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world, ("C",))},
        QuizWorkflowDeps(session, _rag(world)),
    )
    assert state["error"] == MSG_NO_TOPIC_CONTENT


async def test_retrieval_failure_marks_slots_unfillable(session, world):
    a, b = world["topics"]["A"].id, world["topics"]["B"].id
    rag = FakeRAG({a: [_chunk(0.9, topic=a)]}, fail={b})
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world)},
        QuizWorkflowDeps(session, rag, llm=ScriptedChatModel()),
    )
    assert state.get("error") is None
    reasons = {u.topic_id: u.reason for u in state["unfillable_slots"]}
    assert reasons == {b: REASON_RETRIEVAL_FAILED}
    assert {state["slots"][i].topic_id for i in state["slot_content"]} == {a}
    assert any("no content" in w for w in state["warnings"])


async def test_no_retrieved_content_anywhere_is_an_error(session, world):
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world)},
        QuizWorkflowDeps(session, FakeRAG()),
    )
    assert state["error"] == MSG_NO_CONTENT
    assert {u.reason for u in state["unfillable_slots"]} == {REASON_NO_CONTENT}


async def test_compiled_graph_matches_runner(session, world):
    # exclude_seen_questions off so the second run is not filtered by the first
    initial = {"user_id": world["user"].id,
               "request": _config(world, exclude_seen_questions=False)}
    deps = QuizWorkflowDeps(session, _rag(world), llm=ScriptedChatModel())
    via_graph = await build_quiz_generation_workflow(deps).ainvoke(dict(initial))
    via_runner = await run_quiz_generation(dict(initial), deps)
    assert via_graph["slots"] == via_runner["slots"]
    assert via_graph["slot_content"].keys() == via_runner["slot_content"].keys()
    assert via_graph.get("error") is None and via_runner.get("error") is None
    assert len(via_graph["saved_question_ids"]) == len(via_runner["saved_question_ids"]) == 6


async def test_compiled_graph_stops_on_error(session, world):
    rag = FakeRAG()
    result = await build_quiz_generation_workflow(QuizWorkflowDeps(session, rag)).ainvoke(
        {"user_id": world["user"].id, "request": None}
    )
    assert result["error"] == MSG_INVALID_CONFIG
    assert result.get("slots") is None
    assert rag.calls == []


def test_nodes_are_in_design_order():
    assert [name for name, _ in wf.NODES] == [
        "parse_config",
        "select_topics",
        "distribute_questions",
        "retrieve_content",
        "analyze_content",
        "generate_mcq",
        "generate_short",
        "generate_tf",
        "validate_question",
        "extract_citations",
        "save_question",
        "assemble_quiz",
    ]
