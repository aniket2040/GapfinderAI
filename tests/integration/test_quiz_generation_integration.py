"""Quiz generation end to end against a live PostgreSQL (task 11.5).

Real components: the compiled LangGraph quiz workflow, ``RAGEngine`` with
PostgreSQL full-text keyword search and RRF fusion, the built-in question
strategies and prompts, citation mapping and ``Question`` persistence. Only
the models are fakes: hashed bag-of-words embeddings and a chat model that
writes each question from the numbered ``<chunk>`` texts in the prompt it
receives, so the saved questions can be traced back to the retrieved chunks.

Seed data: a syllabus document with three topics of different importance,
notes documents whose chunks are mapped to those topics, an unmapped
syllabus chunk, and a second user whose notes repeat the first user's text.
Each test runs in one rolled-back transaction (fixture ``env`` from the RAG
integration tests) and is skipped when PostgreSQL is unreachable.

Requirements: 3.1 (RAG retrieval per topic), 3.2 (citations), 3.3 (MCQ and
short answer), 3.4 (proportional topic coverage).
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import Counter
from dataclasses import dataclass

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select

from backend.ai.prompts.question_prompts import (
    MCQ_SYSTEM_PROMPT,
    SHORT_ANSWER_SYSTEM_PROMPT,
    TRUE_FALSE_SYSTEM_PROMPT,
)
from backend.ai.question_generator import QuizConfiguration
from backend.ai.rag_engine import RAGEngine
from backend.ai.workflows.quiz_workflow import (
    MSG_TOPICS_NOT_FOUND,
    QuizWorkflowDeps,
    build_quiz_generation_workflow,
    largest_remainder,
)
from backend.infrastructure.vector_store import VectorRecord
from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
from backend.models.document import DocumentType
from backend.models.quiz import DifficultyLevel, Question, QuestionType
from backend.models.topic import MappingMethod
from tests.integration.test_rag_engine_integration import (  # noqa: F401 - fixture
    Env,
    HashingEmbeddingModel,
    env,
)

pytestmark = pytest.mark.requires_db

INVALID_MARKER = 9


# --------------------------------------------------------------------------- #
# Content-aware chat model
# --------------------------------------------------------------------------- #

_SOURCE_RE = re.compile(
    r"\[(\d+)\] Source: [^\n]*\n<chunk>\n(.*?)\n</chunk>", re.DOTALL
)


def _sentence(text_: str) -> str:
    return text_.strip().split(". ")[0].rstrip(".")


def _lead(text_: str, words: int = 5) -> str:
    return " ".join(text_.split()[:words])


class ContentAwareChatModel:
    """Writes one question from source [1] of the prompt it is given.

    The reply type follows the system prompt. Every reply also cites the
    out-of-range source ``INVALID_MARKER``, which the strategy must drop.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def ainvoke(self, messages, **kwargs):
        system, user = messages[0].content, messages[1].content
        sources = {int(n): body for n, body in _SOURCE_RE.findall(user)}
        self.calls.append({"system": system, "sources": sources})
        fact = _sentence(sources[1])
        lead = _lead(fact)
        explanation = f"{fact} [1][{INVALID_MARKER}]"
        citations = [1, INVALID_MARKER]
        if system == MCQ_SYSTEM_PROMPT:
            # Correct option position depends on the content, not always "A".
            correct = "ABCD"[int(hashlib.md5(fact.encode()).hexdigest(), 16) % 4]
            wrong = iter([
                f"It is the reverse of: {fact}",
                f"It is unrelated to: {fact}",
                f"It contradicts: {fact}",
            ])
            options = {k: fact if k == correct else next(wrong) for k in "ABCD"}
            reply = {
                "question_text": f"Which statement about '{lead}' matches your notes?",
                "options": options,
                "correct_answer": correct,
                "explanation": explanation,
                "citations": citations,
            }
        elif system == SHORT_ANSWER_SYSTEM_PROMPT:
            words = fact.split()
            half = len(words) // 2
            reply = {
                "question_text": f"In your own words, explain '{lead}'.",
                "model_answer": fact,
                # Unnormalised weights: the strategy rescales them to sum to 1.
                "key_points": [
                    {"point": " ".join(words[:half]), "weight": 3},
                    {"point": " ".join(words[half:]), "weight": 1},
                ],
                "explanation": explanation,
                "citations": citations,
            }
        elif system == TRUE_FALSE_SYSTEM_PROMPT:
            reply = {
                "statement": f"{fact}.",
                "correct_answer": True,
                "correction": None,
                "explanation": explanation,
                "citations": citations,
            }
        else:  # pragma: no cover - unexpected prompt
            raise AssertionError("unexpected system prompt")
        return AIMessage(content=json.dumps(reply))


# --------------------------------------------------------------------------- #
# Seed data
# --------------------------------------------------------------------------- #

# (key, name, importance, chunk texts); every chunk is longer than the
# workflow's 80-character minimum.
TOPICS = [
    ("diff", "Differentiation", 0.9, [
        "The chain rule differentiates composite functions by multiplying the "
        "derivative of the outer function by the derivative of the inner function.",
        "The product rule states that the derivative of a product equals the first "
        "factor times the derivative of the second plus the second times the first.",
        "The quotient rule gives the derivative of a ratio of two functions using "
        "the denominator squared below the difference of cross products.",
        "Implicit differentiation treats y as a function of x and differentiates "
        "both sides of an equation with respect to x before solving for dy/dx.",
    ]),
    ("integ", "Integration", 0.6, [
        "Integration by parts reverses the product rule and moves the derivative "
        "from one factor of the integrand onto the other factor.",
        "Substitution in integrals replaces an inner expression with a new variable "
        "so that the integrand becomes a simpler standard form.",
        "The fundamental theorem of calculus links definite integrals with "
        "antiderivatives evaluated at the upper and lower limits.",
        "Partial fractions split a rational integrand into simpler fractions whose "
        "antiderivatives are logarithms or inverse tangent functions.",
    ]),
    ("limits", "Limits", 0.3, [
        "A limit describes the value a function approaches as its input gets "
        "arbitrarily close to a point, whether or not it reaches that point.",
        "L'Hopital's rule evaluates indeterminate forms such as zero over zero by "
        "taking the limit of the ratio of the derivatives instead.",
    ]),
]
SYLLABUS_TEXT = (
    "Course syllabus: differentiation, integration and limits are assessed in the "
    "final examination together with applications of the chain rule."
)

# 0.9 : 0.6 : 0.3 over 8 questions: quotas 4, 2.67, 1.33 -> 4, 3, 1
QUESTION_COUNT = 8
EXPECTED_TOPIC_COUNTS = {"diff": 4, "integ": 3, "limits": 1}
# 2.4 / 4.0 / 1.6 -> 2, 4, 2
DIFFICULTY_DISTRIBUTION = {
    DifficultyLevel.EASY: 0.3,
    DifficultyLevel.MEDIUM: 0.5,
    DifficultyLevel.HARD: 0.2,
}
EXPECTED_DIFFICULTY_COUNTS = {
    DifficultyLevel.EASY: 2, DifficultyLevel.MEDIUM: 4, DifficultyLevel.HARD: 2}
# 4.0 / 3.2 / 0.8 -> 4, 3, 1
TYPE_DISTRIBUTION = {
    QuestionType.MULTIPLE_CHOICE: 0.5,
    QuestionType.SHORT_ANSWER: 0.4,
    QuestionType.TRUE_FALSE: 0.1,
}
EXPECTED_TYPE_COUNTS = {
    QuestionType.MULTIPLE_CHOICE: 4,
    QuestionType.SHORT_ANSWER: 3,
    QuestionType.TRUE_FALSE: 1,
}


@dataclass
class Seeded:
    user_a: uuid.UUID
    user_b: uuid.UUID
    topics: dict[str, uuid.UUID]  # user A's topics by key
    topic_b: uuid.UUID
    # chunk id -> (topic key or None, owner user id, content)
    chunks: dict[uuid.UUID, tuple[object, uuid.UUID, str]]
    document_owner: dict[uuid.UUID, uuid.UUID]
    syllabus_chunk: uuid.UUID
    b_chunk: uuid.UUID


def _chunk(doc: Document, index: int, body: str) -> ContentChunk:
    return ContentChunk(
        id=uuid.uuid4(), document_id=doc.id, chunk_index=index, content=body,
        content_hash=hashlib.sha256(body.encode()).hexdigest(),
        token_count=len(body.split()))


def _document(user: User, name: str, kind: DocumentType) -> Document:
    return Document(
        id=uuid.uuid4(), user_id=user.id, file_name=name, file_path=f"k/{name}",
        file_size=1, mime_type="application/pdf", document_type=kind)


async def _seed(env: Env, embedder: HashingEmbeddingModel) -> Seeded:
    db = env.session
    a, b = (User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
                 password_hash="x", full_name=n) for n in ("A", "B"))
    db.add_all([a, b])
    await db.flush()

    syllabus = _document(a, "syllabus.pdf", DocumentType.SYLLABUS)
    notes = {key: _document(a, f"{key}-notes.pdf", DocumentType.NOTES)
             for key, *_ in TOPICS}
    b_notes = _document(b, "b-notes.pdf", DocumentType.NOTES)
    docs = [syllabus, *notes.values(), b_notes]
    db.add_all(docs)
    await db.flush()

    topics = {key: Topic(
        id=uuid.uuid4(), user_id=a.id, syllabus_document_id=syllabus.id,
        name=name, importance=importance, hierarchy_level=2,
        full_path=f"Mathematics > Calculus > {name}",
        description=f"{name} techniques from the calculus syllabus")
        for key, name, importance, _ in TOPICS}
    topic_b = Topic(id=uuid.uuid4(), user_id=b.id, name="Differentiation",
                    importance=1.0, full_path="Mathematics > Calculus > Differentiation")

    chunk_rows: list[ContentChunk] = []
    chunks: dict[uuid.UUID, tuple[object, uuid.UUID, str]] = {}
    mappings: list[tuple[uuid.UUID, uuid.UUID]] = []
    for key, _name, _imp, bodies in TOPICS:
        for i, body in enumerate(bodies):
            row = _chunk(notes[key], i, body)
            chunk_rows.append(row)
            chunks[row.id] = (key, a.id, body)
            mappings.append((topics[key].id, row.id))
    syllabus_row = _chunk(syllabus, 0, SYLLABUS_TEXT)
    chunk_rows.append(syllabus_row)
    chunks[syllabus_row.id] = (None, a.id, SYLLABUS_TEXT)
    # User B's notes repeat user A's chain rule chunk word for word.
    b_body = TOPICS[0][3][0]
    b_row = _chunk(b_notes, 0, b_body)
    chunk_rows.append(b_row)
    chunks[b_row.id] = ("b", b.id, b_body)
    mappings.append((topic_b.id, b_row.id))

    db.add_all([*chunk_rows, *topics.values(), topic_b])
    await db.flush()
    db.add_all([TopicContentMapping(
        topic_id=t, chunk_id=c, confidence_score=0.9,
        mapping_method=MappingMethod.SEMANTIC) for t, c in mappings])
    await db.flush()

    vectors = await embedder.embed_documents([r.content for r in chunk_rows])
    await env.store.upsert(
        [VectorRecord(r.id, v) for r, v in zip(chunk_rows, vectors)],
        model_name=embedder.model_name)
    return Seeded(
        user_a=a.id, user_b=b.id,
        topics={k: t.id for k, t in topics.items()}, topic_b=topic_b.id,
        chunks=chunks, document_owner={d.id: d.user_id for d in docs},
        syllabus_chunk=syllabus_row.id, b_chunk=b_row.id)


@dataclass
class Run:
    env: Env
    data: Seeded
    llm: ContentAwareChatModel
    state: dict
    questions: list[Question]  # in saved order


def _request(data: Seeded, **overrides) -> QuizConfiguration:
    fields = dict(
        topic_ids=[str(data.topics[k]) for k, *_ in TOPICS],
        question_count=QUESTION_COUNT,
        difficulty_distribution=dict(DIFFICULTY_DISTRIBUTION),
        question_type_distribution=dict(TYPE_DISTRIBUTION),
        proportional_coverage=True,
    )
    fields.update(overrides)
    return QuizConfiguration(**fields)


async def _run(env: Env, data: Seeded, embedder, request, user_id=None) -> Run:
    llm = ContentAwareChatModel()
    rag = RAGEngine(embedder, env.store, session=env.session)
    graph = build_quiz_generation_workflow(
        QuizWorkflowDeps(session=env.session, rag_engine=rag, llm=llm))
    # langgraph 0.0.25 counts the conditional-edge hops as steps, so the
    # default recursion limit of 25 is too low for the full graph.
    state = await graph.ainvoke(
        {"user_id": user_id or data.user_a, "request": request},
        config={"recursion_limit": 100})
    ids = state.get("saved_question_ids") or []
    rows = (await env.session.scalars(
        select(Question).where(Question.id.in_(ids)))).all()
    by_id = {q.id: q for q in rows}
    return Run(env, data, llm, state, [by_id[i] for i in ids])


@pytest.fixture
async def run(env):
    embedder = HashingEmbeddingModel()
    data = await _seed(env, embedder)
    return await _run(env, data, embedder, _request(data))


def _topic_key(run: Run, topic_id: uuid.UUID) -> str:
    return next(k for k, t in run.data.topics.items() if t == topic_id)


def _cited_text(run: Run, question: Question) -> str:
    """Content of the question's first cited chunk."""
    return run.data.chunks[uuid.UUID(question.citations[0]["chunk_id"])][2]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


async def test_full_quiz_is_generated_and_saved(run):
    state = run.state
    assert state.get("error") is None
    assert state.get("failed_slots") == []
    assert state.get("unfillable_slots") == []
    assert len(run.questions) == QUESTION_COUNT
    assert all(q.user_id == run.data.user_a for q in run.questions)
    # One LLM call per question; no retries were needed.
    assert len(run.llm.calls) == QUESTION_COUNT
    assert all(q.metadata_["attempts"] == 1 for q in run.questions)


async def test_mcq_questions_are_built_from_retrieved_chunks(run):
    mcqs = [q for q in run.questions
            if q.question_type == QuestionType.MULTIPLE_CHOICE]
    assert len(mcqs) == EXPECTED_TYPE_COUNTS[QuestionType.MULTIPLE_CHOICE]
    for q in mcqs:
        assert sorted(q.options) == ["A", "B", "C", "D"]
        texts = [" ".join(t.split()).casefold() for t in q.options.values()]
        assert len(set(texts)) == 4
        assert q.correct_answer in q.options
        # The correct option is the cited chunk's statement.
        assert q.options[q.correct_answer] == _sentence(_cited_text(run, q))
        assert q.correct_answer == q.correct_answer.upper()
        assert q.model_answer is None
        assert q.metadata_["generation_strategy"] == "MCQGenerationStrategy"


async def test_short_answer_questions_have_model_answer_and_rubric(run):
    shorts = [q for q in run.questions if q.question_type == QuestionType.SHORT_ANSWER]
    assert len(shorts) == EXPECTED_TYPE_COUNTS[QuestionType.SHORT_ANSWER]
    for q in shorts:
        fact = _sentence(_cited_text(run, q))
        assert q.model_answer == fact
        assert q.correct_answer == fact
        assert q.options is None
        key_points = q.metadata_["key_points"]
        assert len(key_points) == 2
        assert sum(kp["weight"] for kp in key_points) == pytest.approx(1.0)
        assert [kp["weight"] for kp in key_points] == pytest.approx([0.75, 0.25])
        assert " ".join(kp["point"] for kp in key_points) == fact


async def test_questions_are_distributed_by_topic_importance(run):
    weights = [imp for _, _, imp, _ in TOPICS]
    assert largest_remainder(weights, QUESTION_COUNT) == [
        EXPECTED_TOPIC_COUNTS[k] for k, *_ in TOPICS]

    saved = Counter(_topic_key(run, q.topic_id) for q in run.questions)
    assert dict(saved) == EXPECTED_TOPIC_COUNTS
    planned = Counter(_topic_key(run, s.topic_id) for s in run.state["slots"])
    assert dict(planned) == EXPECTED_TOPIC_COUNTS

    # Every question of a topic is generated from different leading content.
    for key in EXPECTED_TOPIC_COUNTS:
        firsts = [q.citations[0]["chunk_id"] for q in run.questions
                  if _topic_key(run, q.topic_id) == key]
        assert len(set(firsts)) == len(firsts)


async def test_difficulty_and_type_counts_match_distribution(run):
    assert Counter(q.difficulty for q in run.questions) == EXPECTED_DIFFICULTY_COUNTS
    assert Counter(q.question_type for q in run.questions) == EXPECTED_TYPE_COUNTS
    # Saved rows follow their planned slots one to one, in slot order.
    slots = sorted(run.state["slots"], key=lambda s: s.index)
    assert [(s.topic_id, s.difficulty, s.question_type) for s in slots] == [
        (q.topic_id, q.difficulty, q.question_type) for q in run.questions]
    # Difficulties are mixed within the largest topic, not grouped by topic.
    diff_levels = {q.difficulty for q in run.questions
                   if q.topic_id == run.data.topics["diff"]}
    assert len(diff_levels) > 1


async def test_citations_are_grounded_in_own_topic_and_user(run):
    data = run.data
    all_cited: set[uuid.UUID] = set()
    for q in run.questions:
        key = _topic_key(run, q.topic_id)
        assert q.citations, "every question needs a citation"
        cited = [uuid.UUID(c["chunk_id"]) for c in q.citations]
        assert [uuid.UUID(c) for c in q.source_chunks] == list(dict.fromkeys(cited))
        for c in q.citations:
            chunk_id = uuid.UUID(c["chunk_id"])
            topic, owner, body = data.chunks[chunk_id]
            assert topic == key  # chunk is mapped to the question's own topic
            assert owner == data.user_a
            assert data.document_owner[uuid.UUID(c["document_id"])] == data.user_a
            assert body.startswith(c["snippet"].rstrip(".… ")[:40])
            assert c["file_name"] == f"{key}-notes.pdf"
        all_cited.update(cited)
        assert q.metadata_["source_document_ids"] == list(
            dict.fromkeys(c["document_id"] for c in q.citations))

    assert data.b_chunk not in all_cited
    assert data.syllabus_chunk not in all_cited
    # Prompts only ever contained user A's chunks of the slot's topic.
    a_topic_texts = {body for t, o, body in data.chunks.values()
                     if o == data.user_a and t is not None}
    for call in run.llm.calls:
        assert set(call["sources"].values()) <= a_topic_texts
        assert SYLLABUS_TEXT not in call["sources"].values()

    state = run.state
    assert set(state["question_citations"]) == {s.index for s in state["slots"]}
    assert set(state["source_document_ids"]) <= {
        d for d, owner in data.document_owner.items() if owner == data.user_a}


async def test_invalid_citation_markers_are_dropped(run):
    for q in run.questions:
        assert [c["marker"] for c in q.citations] == [1]
        assert q.metadata_["invalid_citations"] == [INVALID_MARKER]
        assert f"[{INVALID_MARKER}]" not in q.explanation
        assert "[1]" in q.explanation


async def test_other_users_topics_are_rejected(env):
    embedder = HashingEmbeddingModel()
    data = await _seed(env, embedder)
    request = _request(data, topic_ids=[str(data.topics["diff"]), str(data.topic_b)])

    result = await _run(env, data, embedder, request)

    assert result.state["error"] == MSG_TOPICS_NOT_FOUND
    assert result.questions == []
    assert result.llm.calls == []
