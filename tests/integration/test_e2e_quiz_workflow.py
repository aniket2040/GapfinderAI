"""End-to-end test of the complete quiz workflow (task 31.1).

One student goes through the whole journey over HTTP, against a live
PostgreSQL:

1. register and log in;
2. upload a syllabus and a notes file (``POST /api/materials/upload``);
3. process both files (text extraction, chunking, embeddings, vector store);
4. extract topics from the syllabus and map the notes chunks to them;
5. generate a quiz (``POST /api/quizzes/generate``);
6. start an attempt and answer every question
   (``POST /api/quizzes/{id}/attempts``, ``POST /api/attempts/{id}/answers``);
7. evaluate the answers, complete the attempt and read the results
   (``GET /api/attempts/{id}``).

Real components: the FastAPI app with its routers, auth and permissions,
``MaterialService`` with ``LocalFileStorage``, ``DocumentProcessingService``
with ``RecursiveChunkingStrategy``, ``TopicMapper`` with the topic extraction
and content mapping workflows, ``RAGEngine`` with PostgreSQL full-text search,
``QuizGenerator`` with the quiz workflow, ``AttemptService``,
``AnswerService``, ``AnswerEvaluator`` with the evaluation workflow, and every
database table involved. Only the models are fakes: hashed bag-of-words
embeddings, a topic model that answers the extraction, hierarchy and
relevance prompts, a quiz model that writes questions from the numbered
sources in its prompt and a grader that scores by keyword overlap
(``ContentAwareChatModel`` and ``GraderChatModel`` from the quiz generation
and answer evaluation integration tests). No network or API key is needed.

There is no endpoint that completes an attempt yet (``answer_service``
documents it as not implemented), so step 7 marks the attempt completed
directly in the database before reading the results.

The test runs in one rolled-back transaction (fixture ``env`` from the RAG
integration tests) and is skipped when PostgreSQL is unreachable.

Requirements: 1.1 (upload and process materials), 3.1 (generate a quiz from
the materials with RAG), 4.1 (evaluate answers against the expected answers).
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response
from langchain_core.messages import AIMessage
from sqlalchemy import select

from backend.ai.answer_evaluator_service import (
    AnswerEvaluator,
    InlineEvaluationTrigger,
)
from backend.ai.prompts.topic_prompts import (
    TOPIC_EXTRACTION_SYSTEM_PROMPT,
    TOPIC_HIERARCHY_SYSTEM_PROMPT,
    TOPIC_RELEVANCE_SYSTEM_PROMPT,
)
from backend.ai.quiz_generator import QuizGenerator
from backend.ai.rag_engine import RAGEngine
from backend.ai.topic_mapper import TopicMapper
from backend.ai.workflows.topic_mapping_workflow import ContentMappingConfig
from backend.database.base import get_db_session
from backend.infrastructure.file_storage import LocalFileStorage, get_file_storage
from backend.infrastructure.text_chunking import (
    ApproximateTokenCounter,
    RecursiveChunkingStrategy,
)
from backend.main import create_app
from backend.models import ContentChunk, Document, Topic, TopicContentMapping
from backend.models.document import UploadStatus
from backend.models.quiz import (
    Answer,
    AttemptStatus,
    DifficultyLevel,
    Question,
    QuestionType,
    Quiz,
    QuizAttempt,
)
from backend.services.auth_service import AuthService, get_auth_service
from backend.services.document_processing import DocumentProcessingService
from backend.services.evaluation_service import (
    EVALUATION_COMPLETED,
    META_EVALUATION_STATUS,
    get_evaluation_trigger,
)
from backend.services.processing_jobs import (
    InMemoryProcessingJobDispatcher,
    get_processing_job_dispatcher,
)
from backend.services.quiz_service import get_quiz_generator
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.integration.test_answer_evaluation_integration import GraderChatModel
from tests.integration.test_quiz_generation_integration import (
    INVALID_MARKER,
    ContentAwareChatModel,
)
from tests.integration.test_rag_engine_integration import (  # noqa: F401 - fixture
    Env,
    HashingEmbeddingModel,
    env,
)

pytestmark = pytest.mark.requires_db

SECRET = "e2e-quiz-workflow-secret-key-not-for-production"
PASSWORD = "correct horse battery"
SYLLABUS_FILE = "biology-syllabus.txt"
NOTES_FILE = "biology-notes.txt"

MCQ = QuestionType.MULTIPLE_CHOICE
SHORT = QuestionType.SHORT_ANSWER
TF = QuestionType.TRUE_FALSE

# --------------------------------------------------------------------------- #
# Study materials
# --------------------------------------------------------------------------- #

SYLLABUS = (
    "BIOLOGY 101 SYLLABUS\n"
    "1 Photosynthesis\n"
    "2 Cellular Respiration\n"
    "Assessment: final exam 60%, coursework 40%\n"
)

PHOTOSYNTHESIS = "Photosynthesis"
RESPIRATION = "Cellular Respiration"

# One paragraph per chunk (chunk size 60 tokens, see ``_chunker``). Every
# paragraph opens with a different sentence and is longer than the quiz
# workflow's 80-character minimum.
NOTES_PARAGRAPHS = [
    (PHOTOSYNTHESIS,
     "Photosynthesis takes place in the chloroplasts of plant cells, where "
     "chlorophyll absorbs light energy. Chloroplasts contain stacked thylakoid "
     "membranes that hold the light-absorbing pigments and the enzymes needed for "
     "the first stage of the process."),
    (PHOTOSYNTHESIS,
     "The light reactions split water molecules and release oxygen as a by-product. "
     "They also produce ATP and NADPH, which carry chemical energy from the "
     "thylakoid membranes to the enzymes of the next stage of the process."),
    (PHOTOSYNTHESIS,
     "The Calvin cycle uses carbon dioxide from the air to build glucose. It runs "
     "in the stroma of the chloroplast and relies on the ATP and NADPH made by the "
     "light reactions, so it stops when the light reactions stop."),
    (PHOTOSYNTHESIS,
     "Stomata are small pores in the leaf surface that let carbon dioxide enter and "
     "oxygen leave. Guard cells open and close the stomata to control gas exchange "
     "and to limit the loss of water vapour from the leaf during hot weather."),
    (RESPIRATION,
     "Cellular respiration releases energy from glucose inside the mitochondria of "
     "the cell. The energy is stored in molecules of ATP, which then power muscle "
     "contraction, active transport and the building of new proteins in the cell."),
    (RESPIRATION,
     "Glycolysis splits one glucose molecule into two pyruvate molecules in the "
     "cytoplasm. It produces a small net gain of ATP without needing oxygen, and "
     "its products pass on to the mitochondria when oxygen is available to the cell."),
]
NOTES = "\n\n".join(text for _, text in NOTES_PARAGRAPHS)

# Importance 1.0 : 0.5 over 4 questions -> 3 and 1 (largest remainder)
TOPIC_IMPORTANCE = {PHOTOSYNTHESIS: 1.0, RESPIRATION: 0.5}
EXPECTED_TOPIC_COUNTS = {PHOTOSYNTHESIS: 3, RESPIRATION: 1}
QUESTION_COUNT = 4
TYPE_DISTRIBUTION = {"multiple_choice": 0.5, "short_answer": 0.25, "true_false": 0.25}
EXPECTED_TYPE_COUNTS = {MCQ: 2, SHORT: 1, TF: 1}

# The fake relevance check calls a chunk relevant to a topic when it mentions one
# of these words.
TOPIC_KEYWORDS = {
    PHOTOSYNTHESIS: ("photosynthesis", "light reactions", "calvin", "stomata"),
    RESPIRATION: ("respiration", "glycolysis"),
}


# --------------------------------------------------------------------------- #
# Fake topic model
# --------------------------------------------------------------------------- #


class TopicChatModel:
    """Answers the topic extraction, hierarchy and relevance prompts."""

    def __init__(self) -> None:
        self.calls: Counter = Counter()

    async def ainvoke(self, messages, **kwargs):
        system, user = messages[0].content, messages[-1].content
        if system == TOPIC_EXTRACTION_SYSTEM_PROMPT:
            self.calls["extraction"] += 1
            reply: dict[str, Any] = {
                "subject": "Biology 101",
                "topics": [
                    {"name": name, "importance": importance,
                     "source_section": str(number),
                     "description": f"Course unit on {name.lower()}"}
                    for number, (name, importance) in enumerate(
                        TOPIC_IMPORTANCE.items(), start=1)
                ],
            }
        elif system == TOPIC_HIERARCHY_SYSTEM_PROMPT:
            self.calls["hierarchy"] += 1
            reply = {"topics": [{"name": name, "parent": None, "level": 1}
                                for name in TOPIC_IMPORTANCE]}
        elif system == TOPIC_RELEVANCE_SYSTEM_PROMPT:
            self.calls["relevance"] += 1
            topic = user.splitlines()[0].removeprefix("Topic: ")
            chunk = user.split("<chunk>\n", 1)[1].lower()
            hit = any(word in chunk for word in TOPIC_KEYWORDS[topic])
            reply = {"is_relevant": hit, "confidence": 0.9 if hit else 0.1,
                     "reasoning": "keyword match" if hit else "no keyword match"}
        else:  # pragma: no cover - a prompt changed
            raise AssertionError("unexpected topic prompt")
        return AIMessage(content=json.dumps(reply))


# --------------------------------------------------------------------------- #
# The journey
# --------------------------------------------------------------------------- #


def _chunker() -> RecursiveChunkingStrategy:
    # A small, deterministic chunk size so each notes paragraph is one chunk.
    return RecursiveChunkingStrategy(
        chunk_size=60, chunk_overlap=0, token_counter=ApproximateTokenCounter())


@dataclass
class Journey:
    env: Env
    client: AsyncClient
    headers: dict[str, str]
    user_id: uuid.UUID
    embedder: HashingEmbeddingModel
    quiz_llm: ContentAwareChatModel
    grader: GraderChatModel
    topic_llm: TopicChatModel
    # Uploads
    uploads: dict[str, dict] = field(default_factory=dict)  # file name -> response
    processing: dict[str, Any] = field(default_factory=dict)  # file name -> result
    listing: list[dict] = field(default_factory=list)
    # Topics and mappings
    topics: dict[str, uuid.UUID] = field(default_factory=dict)  # name -> id
    notes_chunk_topic: dict[uuid.UUID, uuid.UUID] = field(default_factory=dict)
    # Quiz
    quiz_response: Optional[Response] = None
    quiz_id: Optional[uuid.UUID] = None
    questions: list[Question] = field(default_factory=list)  # in quiz order
    # Attempt
    attempt_started: Optional[Response] = None
    attempt_id: Optional[uuid.UUID] = None
    # question id -> (expected outcome, submitted answer)
    plan: dict[uuid.UUID, tuple[str, str]] = field(default_factory=dict)
    submissions: dict[uuid.UUID, Response] = field(default_factory=dict)
    in_progress_view: Optional[Response] = None
    answers: dict[uuid.UUID, Answer] = field(default_factory=dict)  # by question id
    results_response: Optional[Response] = None

    @property
    def session(self):
        return self.env.session

    @property
    def notes_document_id(self) -> uuid.UUID:
        return uuid.UUID(self.uploads[NOTES_FILE]["document_id"])

    @property
    def notes_chunk_ids(self) -> set[uuid.UUID]:
        return set(self.notes_chunk_topic)

    def question_by_type(self, question_type: QuestionType) -> list[Question]:
        return [q for q in self.questions if q.question_type == question_type]


def _build_app(session, storage, dispatcher, generator, trigger) -> FastAPI:
    app = create_app()

    async def override_db_session() -> AsyncIterator:
        # One shared session in the test's transaction; the real dependency
        # commits after the request as well.
        yield session
        await session.commit()

    auth = AuthService(SECRET, "HS256", access_token_expire_minutes=15)
    store = InMemoryTokenRevocationStore()
    app.dependency_overrides.update({
        get_db_session: override_db_session,
        get_auth_service: lambda: auth,
        get_token_revocation_store: lambda: store,
        get_file_storage: lambda: storage,
        get_processing_job_dispatcher: lambda: dispatcher,
        get_quiz_generator: lambda: generator,
        get_evaluation_trigger: lambda: trigger,
    })
    return app


def _ok(resp: Response, status_code: int) -> dict:
    assert resp.status_code == status_code, resp.text
    return resp.json()


async def _register(client: AsyncClient) -> tuple[uuid.UUID, dict[str, str]]:
    email = f"student-{uuid.uuid4().hex[:8]}@example.com"
    body = _ok(await client.post("/api/auth/register", json={
        "email": email, "password": PASSWORD, "full_name": "Student"}), 201)
    token = _ok(await client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}), 200)
    return uuid.UUID(body["id"]), {"Authorization": f"Bearer {token['access_token']}"}


async def _upload(j: Journey, name: str, text: str, document_type: str) -> None:
    resp = await j.client.post(
        "/api/materials/upload", headers=j.headers,
        data={"document_type": document_type},
        files={"file": (name, text.encode(), "text/plain")})
    j.uploads[name] = _ok(resp, 202)


async def _process_uploads(j: Journey, storage, dispatcher) -> None:
    service = DocumentProcessingService(
        j.session, storage, _chunker(), j.embedder, j.env.store)
    names = {uuid.UUID(u["document_id"]): n for n, u in j.uploads.items()}
    for job in dispatcher.jobs:
        j.processing[names[job.document_id]] = await service.process_document(
            job.document_id)
    j.listing = _ok(await j.client.get("/api/materials", headers=j.headers), 200)[
        "documents"]


async def _map_topics(j: Journey, storage) -> None:
    mapper = TopicMapper(
        j.session, llm=j.topic_llm, storage=storage, embedding_model=j.embedder,
        # Every topic is a candidate; the (fake) relevance check decides.
        mapping_config=ContentMappingConfig(min_similarity=0.0), sleep=_no_sleep)
    syllabus_id = uuid.UUID(j.uploads[SYLLABUS_FILE]["document_id"])
    await mapper.extract_topics(syllabus_id, user_id=j.user_id)
    await mapper.map_content(j.notes_document_id, syllabus_id, user_id=j.user_id)

    topics = (await j.session.scalars(
        select(Topic).where(Topic.user_id == j.user_id))).all()
    j.topics = {t.name: t.id for t in topics}
    rows = (await j.session.execute(
        select(TopicContentMapping.chunk_id, TopicContentMapping.topic_id)
        .join(ContentChunk, ContentChunk.id == TopicContentMapping.chunk_id)
        .where(ContentChunk.document_id == j.notes_document_id))).all()
    j.notes_chunk_topic = {chunk_id: topic_id for chunk_id, topic_id in rows}


async def _no_sleep(_delay: float) -> None:
    return None


async def _generate_quiz(j: Journey) -> None:
    j.quiz_response = await j.client.post(
        "/api/quizzes/generate", headers=j.headers,
        json={
            "topic_ids": [str(t) for t in j.topics.values()],
            "question_count": QUESTION_COUNT,
            "difficulty_distribution": {"medium": 1.0},
            "question_type_distribution": TYPE_DISTRIBUTION,
            "title": "Biology check",
        })
    body = _ok(j.quiz_response, 201)
    j.quiz_id = uuid.UUID(body["quiz_id"])
    ids = [uuid.UUID(q["id"]) for q in body["questions"]]
    rows = (await j.session.scalars(select(Question).where(Question.id.in_(ids)))).all()
    by_id = {q.id: q for q in rows}
    j.questions = [by_id[i] for i in ids]


def _plan_answers(j: Journey) -> None:
    """One right and one wrong multiple choice answer, a wrong true/false answer
    and a short answer that covers only the first rubric key point."""
    mcq_right, mcq_wrong = j.question_by_type(MCQ)
    wrong_key = next(k for k in sorted(mcq_wrong.options) if k != mcq_wrong.correct_answer)
    (tf,) = j.question_by_type(TF)
    (short,) = j.question_by_type(SHORT)
    first_point = short.metadata_["key_points"][0]["point"]
    j.plan = {
        mcq_right.id: ("correct", mcq_right.correct_answer),
        mcq_wrong.id: ("incorrect", wrong_key),
        tf.id: ("incorrect", "false" if tf.correct_answer == "true" else "true"),
        short.id: ("partial", first_point),
    }


async def _take_quiz(j: Journey) -> None:
    j.attempt_started = await j.client.post(
        f"/api/quizzes/{j.quiz_id}/attempts", headers=j.headers)
    j.attempt_id = uuid.UUID(_ok(j.attempt_started, 201)["attempt_id"])

    _plan_answers(j)
    for question in j.questions:
        _, answer = j.plan[question.id]
        j.submissions[question.id] = await j.client.post(
            f"/api/attempts/{j.attempt_id}/answers", headers=j.headers,
            json={"question_id": str(question.id), "answer": answer})
        assert j.submissions[question.id].status_code == 201, j.submissions[question.id].text

    j.in_progress_view = await j.client.get(
        f"/api/attempts/{j.attempt_id}", headers=j.headers)

    rows = (await j.session.scalars(
        select(Answer).where(Answer.attempt_id == j.attempt_id)
        .execution_options(populate_existing=True))).all()
    j.answers = {a.question_id: a for a in rows}


async def _complete_attempt_and_read_results(j: Journey) -> None:
    # No "complete attempt" endpoint exists yet: complete the attempt directly.
    attempt = await j.session.get(QuizAttempt, j.attempt_id)
    attempt.status = AttemptStatus.COMPLETED
    attempt.completed_at = datetime.now(timezone.utc)
    await j.session.commit()
    j.results_response = await j.client.get(
        f"/api/attempts/{j.attempt_id}", headers=j.headers)


@pytest.fixture
async def journey(env, tmp_path):
    session = env.session
    embedder = HashingEmbeddingModel()
    quiz_llm, grader, topic_llm = ContentAwareChatModel(), GraderChatModel(), TopicChatModel()
    storage = LocalFileStorage(tmp_path / "uploads")
    dispatcher = InMemoryProcessingJobDispatcher()
    rag = RAGEngine(embedder, env.store, session=session)
    generator = QuizGenerator(session, rag, llm=quiz_llm, sleep=_no_sleep)
    trigger = InlineEvaluationTrigger(lambda: AnswerEvaluator(
        session, rag_engine=rag, llm=grader, embedding_model=embedder,
        max_attempts=1, sleep=_no_sleep))
    app = _build_app(session, storage, dispatcher, generator, trigger)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        user_id, headers = await _register(client)
        j = Journey(env, client, headers, user_id, embedder, quiz_llm, grader, topic_llm)
        await _upload(j, SYLLABUS_FILE, SYLLABUS, "syllabus")
        await _upload(j, NOTES_FILE, NOTES, "notes")
        await _process_uploads(j, storage, dispatcher)
        await _map_topics(j, storage)
        await _generate_quiz(j)
        await _take_quiz(j)
        await _complete_attempt_and_read_results(j)
        yield j


# --------------------------------------------------------------------------- #
# Helpers for the assertions
# --------------------------------------------------------------------------- #

ANSWER_KEYS = ("correct_answer", "model_answer", "explanation", "key_points")


def _snippet_matches(snippet: str, chunk_text: str) -> bool:
    return chunk_text.startswith(snippet.rstrip(".… ")[:40])


async def _chunk_texts(j: Journey) -> dict[uuid.UUID, str]:
    rows = (await j.session.execute(
        select(ContentChunk.id, ContentChunk.content)
        .where(ContentChunk.document_id == j.notes_document_id))).all()
    return {chunk_id: text for chunk_id, text in rows}


# --------------------------------------------------------------------------- #
# 1. Upload and processing (Req 1.1)
# --------------------------------------------------------------------------- #


async def test_uploaded_materials_are_processed_and_stored(journey):
    j = journey
    assert set(j.uploads) == {SYLLABUS_FILE, NOTES_FILE}
    for name, upload in j.uploads.items():
        assert upload["status"] == "processing"
        assert upload["file_name"] == name

    for name, result in j.processing.items():
        assert result.status == UploadStatus.COMPLETED, name
        assert result.error_message is None

    # The processing result, the listing endpoint and the rows agree.
    assert {d["file_name"]: d["status"] for d in j.listing} == {
        SYLLABUS_FILE: "completed", NOTES_FILE: "completed"}
    assert all(d["processing_error"] is None for d in j.listing)

    documents = {d.file_name: d for d in (await j.session.scalars(
        select(Document).where(Document.user_id == j.user_id)
        .execution_options(populate_existing=True))).all()}
    assert set(documents) == {SYLLABUS_FILE, NOTES_FILE}
    for name, doc in documents.items():
        assert doc.id == uuid.UUID(j.uploads[name]["document_id"])
        assert doc.upload_status == UploadStatus.COMPLETED
        assert doc.uploaded_at is not None and doc.processed_at is not None
        assert doc.processing_error is None
    assert documents[SYLLABUS_FILE].document_type.value == "syllabus"
    assert documents[NOTES_FILE].document_type.value == "notes"

    # One chunk per notes paragraph, in order, with the paragraph's text.
    chunks = (await j.session.scalars(
        select(ContentChunk).where(ContentChunk.document_id == j.notes_document_id)
        .order_by(ContentChunk.chunk_index))).all()
    assert [c.chunk_index for c in chunks] == list(range(len(NOTES_PARAGRAPHS)))
    assert [c.content for c in chunks] == [text for _, text in NOTES_PARAGRAPHS]
    assert j.processing[NOTES_FILE].chunk_count == len(NOTES_PARAGRAPHS)
    assert all(c.token_count > 0 and len(c.content_hash) == 64 for c in chunks)

    # The chunks are searchable by meaning: the Calvin cycle chunk is the best
    # match for a question about it, and it is scoped to this user.
    query = await j.embedder.embed_query("How does the Calvin cycle build glucose?")
    (best,) = await j.env.store.similarity_search(query, user_id=j.user_id, top_k=1)
    assert best.content == NOTES_PARAGRAPHS[2][1]
    assert best.file_name == NOTES_FILE
    assert await j.env.store.similarity_search(query, user_id=uuid.uuid4()) == []


async def test_notes_are_mapped_to_syllabus_topics(journey):
    j = journey
    assert set(j.topics) == {PHOTOSYNTHESIS, RESPIRATION}
    assert j.topic_llm.calls["extraction"] == 1 and j.topic_llm.calls["hierarchy"] == 1

    # Every paragraph is mapped to exactly the topic it is about.
    chunks = (await j.session.scalars(
        select(ContentChunk).where(ContentChunk.document_id == j.notes_document_id)
        .order_by(ContentChunk.chunk_index))).all()
    assert len(j.notes_chunk_topic) == len(NOTES_PARAGRAPHS)
    for chunk, (topic_name, _) in zip(chunks, NOTES_PARAGRAPHS):
        assert j.notes_chunk_topic[chunk.id] == j.topics[topic_name]


# --------------------------------------------------------------------------- #
# 2. Quiz generation (Req 3.1)
# --------------------------------------------------------------------------- #


async def test_quiz_is_generated_from_the_materials(journey):
    j = journey
    body = j.quiz_response.json()
    assert body["title"] == "Biology check"
    assert body["requested_question_count"] == body["generated_question_count"] == QUESTION_COUNT
    assert body["is_partial"] is False
    assert body["failed_slots"] == [] and body["skipped_topics"] == []
    # The quiz was written from the uploaded notes only.
    assert body["source_document_ids"] == [str(j.notes_document_id)]

    preview = body["questions"]
    assert Counter(q["topic_id"] for q in preview) == {
        str(j.topics[name]): n for name, n in EXPECTED_TOPIC_COUNTS.items()}
    assert Counter(q["question_type"] for q in preview) == {
        t.value: n for t, n in EXPECTED_TYPE_COUNTS.items()}
    for q in preview:
        assert (q["options"] is not None) == (q["question_type"] == "multiple_choice")
    # The preview never reveals the answers.
    for key in ANSWER_KEYS:
        assert f'"{key}"' not in j.quiz_response.text

    # Saved quiz and questions.
    quiz = await j.session.get(Quiz, j.quiz_id)
    assert quiz.user_id == j.user_id and quiz.title == "Biology check"
    assert quiz.question_ids == [q["id"] for q in preview]
    assert len(j.questions) == QUESTION_COUNT
    for question in j.questions:
        assert question.user_id == j.user_id
        assert question.difficulty == DifficultyLevel.MEDIUM
        assert question.question_text and question.correct_answer
        assert question.explanation
        assert question.topic_id in j.topics.values()
    for mcq in j.question_by_type(MCQ):
        assert sorted(mcq.options) == ["A", "B", "C", "D"]
        assert mcq.correct_answer in mcq.options
    (short,) = j.question_by_type(SHORT)
    assert short.model_answer and len(short.metadata_["key_points"]) == 2


async def test_every_question_cites_the_uploaded_notes(journey):
    j = journey
    texts = await _chunk_texts(j)
    preview = {q["id"]: q for q in j.quiz_response.json()["questions"]}

    for question in j.questions:
        assert question.citations, "every question needs a citation"
        cited = [uuid.UUID(c["chunk_id"]) for c in question.citations]
        assert [uuid.UUID(c) for c in question.source_chunks] == list(dict.fromkeys(cited))
        for c in question.citations:
            chunk_id = uuid.UUID(c["chunk_id"])
            # The chunk is one of the uploaded notes, mapped to the question's topic.
            assert chunk_id in j.notes_chunk_ids
            assert j.notes_chunk_topic[chunk_id] == question.topic_id
            assert uuid.UUID(c["document_id"]) == j.notes_document_id
            assert c["file_name"] == NOTES_FILE
            assert _snippet_matches(c["snippet"], texts[chunk_id])
        assert question.metadata_["source_document_ids"] == [str(j.notes_document_id)]
        # Citation markers that do not point at a source were dropped.
        assert f"[{INVALID_MARKER}]" not in question.explanation

        # The same sources are shown to the student before answering.
        shown = preview[str(question.id)]["citations"]
        assert shown and all(c["file_name"] == NOTES_FILE for c in shown)
        assert {c["document_id"] for c in shown} == {str(j.notes_document_id)}
        explanation = preview[str(question.id)]["why_this_question"]
        assert explanation["sources"]

    # Every prompt held only chunks of the user's notes (never the syllabus).
    notes_texts = set(texts.values())
    assert len(j.quiz_llm.calls) == QUESTION_COUNT
    for call in j.quiz_llm.calls:
        assert call["sources"] and set(call["sources"].values()) <= notes_texts


# --------------------------------------------------------------------------- #
# 3. Taking the quiz and evaluation (Req 4.1)
# --------------------------------------------------------------------------- #


async def test_attempt_and_answers_are_stored(journey):
    j = journey
    started = j.attempt_started.json()
    assert started["status"] == "in_progress" and started["attempt_number"] == 1
    assert [q["id"] for q in started["questions"]] == [str(q.id) for q in j.questions]

    attempt = await j.session.get(QuizAttempt, j.attempt_id, populate_existing=True)
    assert attempt.quiz_id == j.quiz_id and attempt.user_id == j.user_id
    assert attempt.status == AttemptStatus.COMPLETED and attempt.completed_at is not None

    assert set(j.answers) == {q.id for q in j.questions}
    for question in j.questions:
        _, submitted = j.plan[question.id]
        answer = j.answers[question.id]
        assert answer.attempt_id == j.attempt_id
        assert answer.submitted_at is not None
        # The planned answers are already in the normalised form of their type
        # (option key, "true"/"false", free text).
        assert answer.student_answer == submitted
        submitted_body = j.submissions[question.id].json()
        assert submitted_body["answer_id"] == str(answer.id)
        assert submitted_body["progress"]["total"] == QUESTION_COUNT

    # While the attempt was in progress, nothing about the answers was shown.
    in_progress = j.in_progress_view.json()
    assert in_progress["status"] == "in_progress" and in_progress["results"] is None
    assert in_progress["progress"] == {"answered": QUESTION_COUNT, "total": QUESTION_COUNT}
    assert set(in_progress["answered_question_ids"]) == {str(q.id) for q in j.questions}
    for key in ANSWER_KEYS + ("feedback",):
        assert f'"{key}"' not in j.in_progress_view.text


async def test_answers_are_evaluated_and_scored(journey):
    j = journey
    for question in j.questions:
        outcome, _ = j.plan[question.id]
        answer = j.answers[question.id]

        # Evaluation was saved on the answer.
        assert answer.evaluated_at is not None
        assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_COMPLETED
        assert answer.evaluation_score is not None
        assert 0.0 <= answer.evaluation_score <= 1.0
        assert 0.0 <= answer.evaluation_confidence <= 1.0
        assert answer.evaluation_feedback
        assert answer.partial_credit_details["evaluation_method"]

        if outcome == "correct":
            assert answer.evaluation_score == 1.0
            assert answer.evaluation_feedback.startswith("Correct")
        elif outcome == "incorrect":
            assert answer.evaluation_score == 0.0
            assert answer.partial_credit_details["evaluation_method"] == "exact_match"
            if question.question_type == MCQ:
                assert f"The correct answer is {question.correct_answer}:" in (
                    answer.evaluation_feedback)
            else:
                assert f"The statement is {question.correct_answer}." in (
                    answer.evaluation_feedback)
        else:
            # Short answer with one of two rubric key points: partial credit.
            assert 0.0 < answer.evaluation_score < 1.0
            details = answer.partial_credit_details
            points = [kp["point"] for kp in question.metadata_["key_points"]]
            assert details["key_points_present"] == [points[0]]
            assert details["key_points_missing"] == [points[1]]
            assert details["evaluation_method"] == "semantic_llm"

    # Objective answers were graded without the grader model; the short answer
    # was graded once, from the user's notes.
    (call,) = j.grader.calls
    assert set(call["sources"].values()) <= set((await _chunk_texts(j)).values())


async def test_wrong_and_partial_answers_cite_the_source_material(journey):
    j = journey
    texts = await _chunk_texts(j)
    for question in j.questions:
        outcome, _ = j.plan[question.id]
        answer = j.answers[question.id]
        citations = answer.evaluation_citations or []
        if outcome in ("incorrect", "partial"):
            assert citations, f"{question.question_type.value}: feedback must cite sources"

        # Markers are numbered 1..n and every citation is a chunk of the notes
        # about the question's topic.
        assert [c["marker"] for c in citations] == list(range(1, len(citations) + 1))
        for c in citations:
            chunk_id = uuid.UUID(c["chunk_id"])
            assert chunk_id in j.notes_chunk_ids
            assert j.notes_chunk_topic[chunk_id] == question.topic_id
            assert uuid.UUID(c["document_id"]) == j.notes_document_id
            assert c["file_name"] == NOTES_FILE
            assert _snippet_matches(c["snippet"], texts[chunk_id])
        # Every [n] in the feedback points at a saved citation.
        used = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]",
                                               answer.evaluation_feedback)
                for n in re.split(r"\s*,\s*", group)}
        assert used <= {c["marker"] for c in citations}
        if outcome in ("incorrect", "partial"):
            assert "What to review:" in answer.evaluation_feedback


# --------------------------------------------------------------------------- #
# 4. Results as the student sees them
# --------------------------------------------------------------------------- #


async def test_completed_attempt_returns_results_with_citations(journey):
    j = journey
    data = _ok(j.results_response, 200)
    assert data["attempt_id"] == str(j.attempt_id) and data["quiz_id"] == str(j.quiz_id)
    assert data["status"] == "completed" and data["completed_at"] is not None
    assert data["progress"] == {"answered": QUESTION_COUNT, "total": QUESTION_COUNT}

    results = data["results"]
    # In quiz order, one result per question.
    assert [r["question_id"] for r in results] == [str(q.id) for q in j.questions]
    for question, result in zip(j.questions, results):
        outcome, _ = j.plan[question.id]
        stored = j.answers[question.id]
        assert result["student_answer"] == stored.student_answer
        assert result["score"] == pytest.approx(stored.evaluation_score)
        assert result["is_correct"] is (outcome == "correct")
        assert result["feedback"] == stored.evaluation_feedback
        assert result["evaluated_at"] is not None
        assert result["confidence"] == pytest.approx(stored.evaluation_confidence)
        assert result["confidence_label"]
        assert result["evaluation_explanation"]["method"]
        shown = result["citations"]
        assert len(shown) == len(stored.evaluation_citations)
        if outcome != "correct":
            assert shown, "wrong and partial answers must show their sources"
        for c in shown:
            assert c["file_name"] == NOTES_FILE
            assert c["document_id"] == str(j.notes_document_id)
            assert c["snippet"]

    # Exactly the one correctly answered question has full credit.
    assert [r["is_correct"] for r in results] == [
        j.plan[q.id][0] == "correct" for q in j.questions]
    assert sum(r["is_correct"] for r in results) == 1
