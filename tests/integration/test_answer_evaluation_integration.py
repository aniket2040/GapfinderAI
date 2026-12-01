"""Answer evaluation end to end against a live PostgreSQL (task 13.6).

Real components: the compiled LangGraph evaluation workflow, the built-in
MCQ / true-false / short-answer strategies, ``RAGEngine`` with PostgreSQL
full-text keyword search and RRF fusion, the evaluation prompt, citation
mapping, the feedback templates and ``Answer`` persistence. Only the models
are fakes: hashed bag-of-words embeddings (also used for the semantic
similarity of answers) and a grader chat model that reads the prompt it is
given (rubric key points, student answer, numbered ``<chunk>`` sources) and
grades by keyword overlap.

Seed data: user A's photosynthesis notes (three chunks mapped to the
"Photosynthesis" topic), a respiration chunk mapped to another topic of
user A, and user B's notes that repeat A's Calvin cycle chunk word for word.
Each test runs in one rolled-back transaction (fixture ``env`` from the RAG
integration tests) and is skipped when PostgreSQL is unreachable.

Requirements: 4.1 (evaluation by question type), 4.2 (partial credit with
feedback), 4.3 (citations for incorrect answers), 4.4 (semantic similarity),
4.5 (grounded explanations).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select

from backend.ai.prompts.evaluation_prompts import EVALUATION_SYSTEM_PROMPT
from backend.ai.rag_engine import RAGEngine
from backend.ai.workflows.evaluation_workflow import (
    MSG_QUESTION_NOT_FOUND,
    EvaluationWorkflowDeps,
    build_evaluation_workflow,
)
from backend.infrastructure.vector_store import VectorRecord
from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
from backend.models.document import DocumentType
from backend.models.quiz import (
    Answer,
    DifficultyLevel,
    Question,
    QuestionType,
    Quiz,
    QuizAttempt,
)
from backend.models.topic import MappingMethod
from tests.integration.test_rag_engine_integration import (  # noqa: F401 - fixture
    Env,
    HashingEmbeddingModel,
    _tokens,
    env,
)

pytestmark = pytest.mark.requires_db

RECURSION_LIMIT = 100


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class CountingEmbeddingModel(HashingEmbeddingModel):
    """Hashing embeddings that count document embedding calls."""

    def __init__(self) -> None:
        super().__init__()
        self.document_calls: list[list[str]] = []

    async def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return await super().embed_documents(texts)


_KEY_POINT_RE = re.compile(r"^- (.+) \((\d+\.\d+)\)$", re.MULTILINE)
_SOURCE_RE = re.compile(
    r"\[(\d+)\] Source: [^\n]*\n<chunk>\n(.*?)\n</chunk>", re.DOTALL
)
_STUDENT_RE = re.compile(r"<student_answer>\n(.*?)\n</student_answer>", re.DOTALL)
PRESENT_THRESHOLD = 0.8


def _overlap(point: str, text_: str) -> float:
    wanted = set(_tokens(point))
    return len(wanted & set(_tokens(text_))) / len(wanted) if wanted else 0.0


class GraderChatModel:
    """Grades by keyword overlap of each rubric key point with the answer.

    A key point is present when at least 80% of its tokens occur in the
    answer. The score is the summed weight of the present points. Each
    missing point is explained with a citation of the source that shares
    the most tokens with it.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def ainvoke(self, messages, **kwargs):
        system, user = messages[0].content, messages[1].content
        assert system == EVALUATION_SYSTEM_PROMPT
        key_block = user.split("<key_points>\n", 1)[1].split("\n</key_points>", 1)[0]
        key_points = [(p, float(w)) for p, w in _KEY_POINT_RE.findall(key_block)]
        answer = _STUDENT_RE.search(user).group(1)
        sources = {int(n): body for n, body in _SOURCE_RE.findall(user)}
        present = [p for p, _ in key_points if _overlap(p, answer) >= PRESENT_THRESHOLD]
        missing = [p for p, _ in key_points if p not in present]
        score = round(sum(w for p, w in key_points if p in present), 4)

        cited: list[int] = []
        parts = [f"You explained: {'; '.join(present)}." if present else
                 "Your answer does not cover the expected ideas."]
        for point in missing:
            if not sources:
                parts.append(f"Review: {point}.")
                continue
            best = max(sorted(sources), key=lambda n: _overlap(point, sources[n]))
            cited.append(best)
            parts.append(f"Review: {point} [{best}].")
        self.calls.append({
            "key_points": key_points, "answer": answer, "sources": sources,
            "present": present, "missing": missing, "cited": cited,
        })
        reply = {
            "key_points_present": present,
            "key_points_missing": missing,
            "misconceptions": [],
            "score": score,
            "feedback": " ".join(parts),
            "citations": list(dict.fromkeys(cited)),
            "reasoning": f"{len(present)} of {len(key_points)} key points present.",
        }
        return AIMessage(content=json.dumps(reply))


# --------------------------------------------------------------------------- #
# Seed data
# --------------------------------------------------------------------------- #

NOTES_FILE = "biology-notes.pdf"
CHLOROPLAST = (
    "Photosynthesis takes place in the chloroplasts of plant cells, where "
    "chlorophyll absorbs light energy."
)
LIGHT = (
    "The light reactions split water molecules and release oxygen as a by-product "
    "of photosynthesis."
)
CALVIN = (
    "The Calvin cycle uses carbon dioxide from the air to build glucose with the "
    "energy captured during photosynthesis."
)
RESPIRATION = "Mitochondria release energy from glucose through cellular respiration."

MODEL_ANSWER = (
    "The light reactions split water and release oxygen, and the Calvin cycle "
    "uses carbon dioxide to build glucose."
)
KP_LIGHT = "light reactions split water and release oxygen"
KP_CALVIN = "Calvin cycle uses carbon dioxide to build glucose"
KP_WEIGHTS = {KP_LIGHT: 0.6, KP_CALVIN: 0.4}

PARTIAL_ANSWER = "The light reactions split water and release oxygen gas."
# Same words as the model answer in another order: cosine similarity 1.
FULL_ANSWER = (
    "The Calvin cycle uses carbon dioxide to build glucose, and the light "
    "reactions split water and release oxygen."
)
TF_CORRECTION = "The light reactions release oxygen, not carbon dioxide."


@dataclass
class Seeded:
    user_a: uuid.UUID
    user_b: uuid.UUID
    topic: uuid.UUID  # A's photosynthesis topic
    chunks: dict[str, uuid.UUID]  # key -> chunk id
    documents: dict[str, uuid.UUID]  # file name -> document id
    questions: dict[str, Question] = field(default_factory=dict)
    quiz: Optional[Quiz] = None

    @property
    def topic_chunks(self) -> set[uuid.UUID]:
        return {self.chunks[k] for k in ("chloroplast", "light", "calvin")}


def _citation(marker: int, chunk: ContentChunk, doc: Document) -> dict:
    return {
        "marker": marker,
        "chunk_id": str(chunk.id),
        "document_id": str(doc.id),
        "file_name": doc.file_name,
        "chunk_index": chunk.chunk_index,
        "snippet": chunk.content[:80],
        "relevance_score": 0.9,
        "metadata": {"document_type": "notes"},
    }


async def _seed(env: Env, embedder: HashingEmbeddingModel) -> Seeded:
    db = env.session
    a, b = (User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
                 password_hash="x", full_name=n) for n in ("A", "B"))
    db.add_all([a, b])
    await db.flush()

    def document(user: User, name: str) -> Document:
        return Document(
            id=uuid.uuid4(), user_id=user.id, file_name=name, file_path=f"k/{name}",
            file_size=1, mime_type="application/pdf", document_type=DocumentType.NOTES)

    notes, cells, b_notes = (document(a, NOTES_FILE), document(a, "cells.pdf"),
                             document(b, "b-notes.pdf"))
    db.add_all([notes, cells, b_notes])
    await db.flush()

    def chunk(doc: Document, index: int, body: str) -> ContentChunk:
        return ContentChunk(
            id=uuid.uuid4(), document_id=doc.id, chunk_index=index, content=body,
            content_hash=hashlib.sha256(body.encode()).hexdigest(),
            token_count=len(body.split()))

    rows = {
        "chloroplast": chunk(notes, 0, CHLOROPLAST),
        "light": chunk(notes, 1, LIGHT),
        "calvin": chunk(notes, 2, CALVIN),
        "respiration": chunk(cells, 0, RESPIRATION),
        "b_calvin": chunk(b_notes, 0, CALVIN),
    }
    photo = Topic(id=uuid.uuid4(), user_id=a.id, name="Photosynthesis")
    resp = Topic(id=uuid.uuid4(), user_id=a.id, name="Respiration")
    b_topic = Topic(id=uuid.uuid4(), user_id=b.id, name="Photosynthesis")
    db.add_all([*rows.values(), photo, resp, b_topic])
    await db.flush()
    mapping = {"chloroplast": photo, "light": photo, "calvin": photo,
               "respiration": resp, "b_calvin": b_topic}
    db.add_all([TopicContentMapping(
        topic_id=mapping[k].id, chunk_id=rows[k].id, confidence_score=0.9,
        mapping_method=MappingMethod.SEMANTIC) for k in rows])
    await db.flush()

    vectors = await embedder.embed_documents([r.content for r in rows.values()])
    await env.store.upsert(
        [VectorRecord(r.id, v) for r, v in zip(rows.values(), vectors)],
        model_name=embedder.model_name)

    def question(qtype: QuestionType, text_: str, correct: str, explanation: str,
                 cited: list[str], **extra) -> Question:
        citations = [_citation(i, rows[k], notes) for i, k in enumerate(cited, 1)]
        return Question(
            id=uuid.uuid4(), user_id=a.id, topic_id=photo.id, question_type=qtype,
            difficulty=DifficultyLevel.MEDIUM, question_text=text_,
            correct_answer=correct, explanation=explanation,
            source_chunks=[c["chunk_id"] for c in citations], citations=citations,
            **extra)

    options = {"A": "Mitochondria", "B": "Chloroplasts", "C": "Nucleus",
               "D": "Ribosomes"}
    questions = {
        "mcq": question(
            QuestionType.MULTIPLE_CHOICE, "Where does photosynthesis take place?",
            "B", "Photosynthesis takes place in the chloroplasts [1].",
            ["chloroplast"], options=options),
        # No stored citations: feedback must be grounded by retrieval.
        "mcq_uncited": question(
            QuestionType.MULTIPLE_CHOICE,
            "Which organelle absorbs light energy for photosynthesis?",
            "B", "Chlorophyll in the chloroplasts absorbs light energy.",
            [], options=options),
        "tf": question(
            QuestionType.TRUE_FALSE,
            "The light reactions of photosynthesis release carbon dioxide.",
            "false", "Water is split and oxygen is released [1].", ["light"],
            metadata_={"correction": TF_CORRECTION}),
        "short": question(
            QuestionType.SHORT_ANSWER,
            "Explain how photosynthesis produces oxygen and glucose.",
            MODEL_ANSWER, "Light reactions [1] and the Calvin cycle [2].",
            ["light", "calvin"], model_answer=MODEL_ANSWER,
            metadata_={"key_points": [{"point": p, "weight": w}
                                      for p, w in KP_WEIGHTS.items()]}),
    }
    db.add_all(questions.values())
    await db.flush()
    quiz = Quiz(id=uuid.uuid4(), user_id=a.id, title="Photosynthesis check",
                configuration={}, question_ids=[str(q.id) for q in questions.values()])
    db.add(quiz)
    await db.flush()
    return Seeded(
        user_a=a.id, user_b=b.id, topic=photo.id,
        chunks={k: r.id for k, r in rows.items()},
        documents={d.file_name: d.id for d in (notes, cells, b_notes)},
        questions=questions, quiz=quiz)


async def _answer(env: Env, data: Seeded, key: str, text_: str) -> Answer:
    """A submitted answer in its own attempt by user A."""
    attempt = QuizAttempt(id=uuid.uuid4(), quiz_id=data.quiz.id, user_id=data.user_a)
    env.session.add(attempt)
    await env.session.flush()
    answer = Answer(id=uuid.uuid4(), attempt_id=attempt.id,
                    question_id=data.questions[key].id, student_answer=text_)
    env.session.add(answer)
    await env.session.flush()
    return answer


@dataclass
class Harness:
    env: Env
    data: Seeded
    embedder: CountingEmbeddingModel
    grader: GraderChatModel
    graph: object

    async def evaluate(self, key: str, text_: str) -> tuple[dict, Answer]:
        answer = await _answer(self.env, self.data, key, text_)
        state = await self.graph.ainvoke(
            {"answer_id": str(answer.id)}, config={"recursion_limit": RECURSION_LIMIT})
        await self.env.session.refresh(answer)
        return state, answer


@pytest.fixture
async def harness(env):
    embedder = CountingEmbeddingModel()
    data = await _seed(env, embedder)
    embedder.document_calls.clear()
    grader = GraderChatModel()
    rag = RAGEngine(embedder, env.store, session=env.session)
    graph = build_evaluation_workflow(EvaluationWorkflowDeps(
        session=env.session, rag_engine=rag, llm=grader, embedding_model=embedder))
    return Harness(env, data, embedder, grader, graph)


def _cosine(text_a: str, text_b: str) -> float:
    """Cosine of the hashing embeddings, computed here independently."""
    model = HashingEmbeddingModel()
    a, b = model._embed(text_a), model._embed(text_b)
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def _markers(feedback: str) -> list[int]:
    return [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", feedback)
            for n in re.split(r"\s*,\s*", group)]


def _assert_completed(answer: Answer) -> None:
    assert answer.evaluated_at is not None
    assert answer.metadata_["evaluation_status"] == "completed"
    assert [c["marker"] for c in answer.evaluation_citations] == list(
        range(1, len(answer.evaluation_citations) + 1))
    # Every marker in the feedback points at a saved citation.
    assert set(_markers(answer.evaluation_feedback)) <= {
        c["marker"] for c in answer.evaluation_citations}


# --------------------------------------------------------------------------- #
# Objective questions
# --------------------------------------------------------------------------- #


async def test_mcq_correct_answer_gets_full_score(harness):
    state, answer = await harness.evaluate("mcq", "B")

    assert state.get("error") is None and state["saved"] is True
    assert answer.evaluation_score == 1.0
    assert answer.evaluation_confidence == 1.0
    _assert_completed(answer)
    details = answer.partial_credit_details
    assert details["evaluation_method"] == "exact_match"
    assert details["feedback_scenario"] == "correct"
    assert details["is_correct"] is True
    assert answer.evaluation_feedback.startswith("Correct!")
    assert "Source material:" in answer.evaluation_feedback
    assert harness.grader.calls == []
    assert harness.embedder.document_calls == []


async def test_mcq_incorrect_answer_names_correct_option_and_cites_notes(harness):
    data = harness.data
    state, answer = await harness.evaluate("mcq", "A")

    assert answer.evaluation_score == 0.0
    assert answer.evaluation_confidence == 1.0
    _assert_completed(answer)
    feedback = answer.evaluation_feedback
    assert feedback.startswith("Not quite.")
    assert "The correct answer is B: Chloroplasts." in feedback
    assert "Photosynthesis takes place in the chloroplasts [1]." in feedback
    assert f"What to review:\n[1] {NOTES_FILE}, section 1" in feedback
    (citation,) = answer.evaluation_citations
    assert uuid.UUID(citation["chunk_id"]) == data.chunks["chloroplast"]
    assert uuid.UUID(citation["document_id"]) == data.documents[NOTES_FILE]
    assert answer.partial_credit_details["selected_option"] == "A"
    assert answer.partial_credit_details["feedback_scenario"] == "incorrect"
    assert harness.grader.calls == []


async def test_mcq_without_stored_citations_is_grounded_by_retrieval(harness):
    data = harness.data
    _, answer = await harness.evaluate("mcq_uncited", "C")

    assert answer.evaluation_score == 0.0
    _assert_completed(answer)
    cited = [uuid.UUID(c["chunk_id"]) for c in answer.evaluation_citations]
    assert 1 <= len(cited) <= 2
    # Retrieved from user A's photosynthesis notes only.
    assert set(cited) <= data.topic_chunks
    assert data.chunks["chloroplast"] in cited
    assert "What to review:" in answer.evaluation_feedback
    assert "The correct answer is B: Chloroplasts." in answer.evaluation_feedback


async def test_true_false_incorrect_answer_shows_correction(harness):
    data = harness.data
    _, answer = await harness.evaluate("tf", "true")

    assert answer.evaluation_score == 0.0
    _assert_completed(answer)
    feedback = answer.evaluation_feedback
    assert "The statement is false." in feedback
    assert f"Correct statement: {TF_CORRECTION}" in feedback
    assert f"What to review:\n[1] {NOTES_FILE}, section 2" in feedback
    (citation,) = answer.evaluation_citations
    assert uuid.UUID(citation["chunk_id"]) == data.chunks["light"]

    _, correct = await harness.evaluate("tf", "False")
    assert correct.evaluation_score == 1.0
    assert correct.evaluation_feedback.startswith("Correct! The statement is false.")
    assert harness.grader.calls == []


# --------------------------------------------------------------------------- #
# Short answers
# --------------------------------------------------------------------------- #


async def test_short_answer_partial_credit(harness):
    data = harness.data
    state, answer = await harness.evaluate("short", PARTIAL_ANSWER)

    assert state.get("error") is None
    _assert_completed(answer)
    similarity = _cosine(MODEL_ANSWER, PARTIAL_ANSWER)
    assert 0.0 < similarity < 1.0
    llm_score = KP_WEIGHTS[KP_LIGHT]
    assert answer.evaluation_score == pytest.approx(
        0.3 * similarity + 0.7 * llm_score, abs=1e-4)
    assert 0.0 < answer.evaluation_score < 1.0

    details = answer.partial_credit_details
    assert details["evaluation_method"] == "semantic_llm"
    assert details["feedback_scenario"] == "partial_credit"
    assert details["similarity"] == pytest.approx(similarity, abs=1e-4)
    assert details["llm_score"] == pytest.approx(llm_score)
    assert details["rubric_score"] == pytest.approx(llm_score)
    assert details["key_points_present"] == [KP_LIGHT]
    assert details["key_points_missing"] == [KP_CALVIN]
    assert details["context_retrieved"] is True
    assert details["is_correct"] is False
    assert answer.evaluation_confidence == pytest.approx(
        0.4 + 0.4 * (1 - abs(similarity - llm_score)) + 0.2, abs=1e-4)

    # The grader saw only user A's photosynthesis chunks, numbered [1]..[n].
    (call,) = harness.grader.calls
    assert call["answer"] == PARTIAL_ANSWER
    assert call["key_points"] == [(KP_LIGHT, 0.6), (KP_CALVIN, 0.4)]
    assert set(call["sources"].values()) == {CHLOROPLAST, LIGHT, CALVIN}
    assert RESPIRATION not in call["sources"].values()
    retrieved = answer.metadata_["evaluation"]["retrieved_chunk_ids"]
    assert {uuid.UUID(c) for c in retrieved} == data.topic_chunks
    assert data.chunks["b_calvin"] not in {uuid.UUID(c) for c in retrieved}

    # The source explaining the missing point is cited and renumbered to [1].
    (citation,) = answer.evaluation_citations
    assert call["sources"][call["cited"][0]] == CALVIN
    assert uuid.UUID(citation["chunk_id"]) == data.chunks["calvin"]
    assert uuid.UUID(citation["document_id"]) == data.documents[NOTES_FILE]
    feedback = answer.evaluation_feedback
    assert feedback.startswith("Partly correct: you earned "
                               f"{round(answer.evaluation_score * 100)}% of the credit.")
    assert f"Review: {KP_CALVIN} [1]." in feedback
    assert f"Covered: {KP_LIGHT}." in feedback
    assert f"Missing: {KP_CALVIN}." in feedback
    assert f"What to review:\n[1] {NOTES_FILE}, section 3" in feedback
    assert _markers(feedback.split("What to review:")[0]) == [1]
    assert len(harness.embedder.document_calls) == 1


async def test_short_answer_full_credit_is_order_independent(harness):
    _, answer = await harness.evaluate("short", FULL_ANSWER)

    assert _cosine(MODEL_ANSWER, FULL_ANSWER) == pytest.approx(1.0)
    assert answer.evaluation_score == pytest.approx(1.0)
    _assert_completed(answer)
    details = answer.partial_credit_details
    assert details["feedback_scenario"] == "full_credit"
    assert details["key_points_present"] == [KP_LIGHT, KP_CALVIN]
    assert details["key_points_missing"] == []
    assert details["is_correct"] is True
    assert answer.evaluation_feedback.startswith("Excellent!")
    # The grader cited nothing, so the question's own citations are kept.
    assert [uuid.UUID(c["chunk_id"]) for c in answer.evaluation_citations] == [
        harness.data.chunks["light"], harness.data.chunks["calvin"]]
    assert "Source material:" in answer.evaluation_feedback


async def test_blank_short_answer_scores_zero_without_model_calls(harness):
    state, answer = await harness.evaluate("short", "   ")

    assert state.get("error") is None
    assert answer.evaluation_score == 0.0
    _assert_completed(answer)
    details = answer.partial_credit_details
    assert details["evaluation_method"] == "empty_answer"
    assert details["feedback_scenario"] == "blank"
    assert details["key_points_missing"] == [KP_LIGHT, KP_CALVIN]
    assert answer.evaluation_feedback.startswith("No answer was given.")
    assert f"Model answer: {MODEL_ANSWER}" in answer.evaluation_feedback
    assert harness.grader.calls == []
    assert harness.embedder.document_calls == []
    assert harness.embedder.query_calls == []


# --------------------------------------------------------------------------- #
# Ad hoc evaluation
# --------------------------------------------------------------------------- #


async def test_ad_hoc_evaluation_is_not_saved(harness):
    data = harness.data
    question = data.questions["short"]
    state = await harness.graph.ainvoke(
        {"question_id": str(question.id), "student_answer": PARTIAL_ANSWER,
         "user_id": str(data.user_a)},
        config={"recursion_limit": RECURSION_LIMIT})

    assert state.get("error") is None
    assert state["saved"] is False
    similarity = _cosine(MODEL_ANSWER, PARTIAL_ANSWER)
    assert state["result"].score == pytest.approx(0.3 * similarity + 0.7 * 0.6, abs=1e-4)
    assert [uuid.UUID(c["chunk_id"]) for c in state["citations"]] == [
        data.chunks["calvin"]]
    assert "What to review:" in state["feedback"]
    count = (await harness.env.session.execute(
        select(Answer).where(Answer.question_id == question.id))).all()
    assert count == []

    # Another user cannot evaluate against A's question.
    denied = await harness.graph.ainvoke(
        {"question_id": str(question.id), "student_answer": PARTIAL_ANSWER,
         "user_id": str(data.user_b)},
        config={"recursion_limit": RECURSION_LIMIT})
    assert denied["error"] == MSG_QUESTION_NOT_FOUND
    assert len(harness.grader.calls) == 1
