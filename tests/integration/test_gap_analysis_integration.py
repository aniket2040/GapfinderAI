"""Gap analysis end to end against a live PostgreSQL (task 15.6).

Real components: the compiled LangGraph gap analysis workflow, answer
aggregation and classification, trend regression, error record loading,
``RAGEngine`` (PostgreSQL full-text keyword search fused with semantic
search), the misconception and synthesis prompts, LLM reply validation,
cross-topic pattern detection, source lookup and recommendation ranking.
Only the models are fakes: hashed bag-of-words embeddings and a tutor chat
model that reads the prompts it is given (``Error n`` blocks with grader
notes and numbered ``<chunk>`` sources; ``Topic n`` / ``Pattern n`` lines)
and answers from their content.

Seed data (user A):

* Topics: "Photosynthesis" (parent, no questions) with children
  "Light Reactions" and "Calvin Cycle"; unrelated "Cell Division" and
  "Genetics".
* Notes: ``photosynthesis-notes.pdf`` (an intro chunk mapped to the parent,
  two chunks per child) and ``cells.pdf`` (one chunk each for the unrelated
  topics), all embedded.
* Three completed attempts on 1, 3 and 6 March 2024 with evaluated answers
  designed so that Light Reactions is weak (38.89%) and improving, Calvin
  Cycle is weak at exactly 40%, Cell Division is strong at exactly 71% and
  Genetics is medium at 70.5%. Short answers are weak in both children
  while their objective questions go better, and both children have a
  grader misconception about where the oxygen comes from.

User B has overlapping topics, notes, questions and wrong answers; none of
it may appear in the analysis. Each test runs in one rolled-back
transaction (fixture ``env`` from the RAG integration tests) and is skipped
when PostgreSQL is unreachable.

Requirements: 5.1 (topic scores), 5.2 (trends), 5.3 (classification),
5.4 (misconceptions), 5.5 (cross-topic conceptual gaps), 5.6 (study
material sections).
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pytest
from langchain_core.messages import AIMessage

from backend.ai.gap.performance import TopicLevel, TrendDirection
from backend.ai.rag_engine import RAGEngine
from backend.ai.workflows.gap_workflow import (
    GapWorkflowDeps,
    build_gap_analysis_workflow,
    build_gap_report_payload,
)
from backend.infrastructure.vector_store import VectorRecord
from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
from backend.models.document import DocumentType
from backend.models.quiz import (
    Answer,
    AttemptStatus,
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

UTC = timezone.utc
NOTES = "photosynthesis-notes.pdf"
CELLS = "cells.pdf"

# --------------------------------------------------------------------------- #
# Seed data
# --------------------------------------------------------------------------- #

P, LR, CC, CD, G = "parent", "light", "calvin", "division", "genetics"
TOPIC_NAMES = {P: "Photosynthesis", LR: "Light Reactions", CC: "Calvin Cycle",
               CD: "Cell Division", G: "Genetics"}
TOPIC_PARENT = {LR: P, CC: P}

# chunk key -> (file, chunk_index, topic, text)
CHUNKS = {
    "intro": (NOTES, 0, P,
              "Photosynthesis converts light energy into chemical energy stored in "
              "glucose. It has two stages: the light reactions and the Calvin cycle."),
    "lr_water": (NOTES, 1, LR,
                 "In the light reactions water is split, and the oxygen released by "
                 "plants comes from water, not from carbon dioxide."),
    "lr_atp": (NOTES, 2, LR,
               "The light reactions on the thylakoid membrane produce ATP and NADPH "
               "from captured light energy."),
    "cc_stroma": (NOTES, 3, CC,
                  "The Calvin cycle takes place in the stroma of the chloroplast."),
    "cc_fix": (NOTES, 4, CC,
               "In the Calvin cycle carbon dioxide is fixed into sugar using ATP and "
               "NADPH; the Calvin cycle does not release oxygen."),
    "cd_mitosis": (CELLS, 0, CD, "Mitosis divides one cell into two identical daughter cells."),
    "g_dna": (CELLS, 1, G, "Genes are sections of DNA that code for proteins."),
}

LR_MISC = "Thinks the oxygen released by plants comes from carbon dioxide"
CC_MISC = "Thinks the oxygen released by photosynthesis comes from carbon dioxide"
LR_KP_WATER = "water is split to release oxygen"
LR_KP_ATP = "ATP and NADPH are produced"
CC_KP_FIX = "carbon dioxide is fixed into sugar"

MT = QuestionType.MULTIPLE_CHOICE
TF = QuestionType.TRUE_FALSE
SA = QuestionType.SHORT_ANSWER

# question key -> (topic, type, text, correct, options, cited chunk)
QUESTIONS = {
    "lr_mcq": (LR, MT, "Which molecule is split during the light reactions?", "B",
               {"A": "Carbon dioxide", "B": "Water", "C": "Glucose", "D": "Oxygen"},
               "lr_water"),
    "lr_tf": (LR, TF, "The light reactions release carbon dioxide.", "false", None,
              "lr_water"),
    "lr_sa": (LR, SA, "Explain what the light reactions produce.",
              "The light reactions split water to release oxygen and produce ATP and NADPH.",
              None, "lr_atp"),
    "cc_mcq": (CC, MT, "Where does the Calvin cycle take place?", "C",
               {"A": "Thylakoid membrane", "B": "Mitochondria", "C": "Stroma",
                "D": "Nucleus"}, "cc_stroma"),
    "cc_tf": (CC, TF, "The Calvin cycle releases oxygen.", "false", None, "cc_fix"),
    "cc_sa": (CC, SA, "Explain how the Calvin cycle builds glucose.",
              "Carbon dioxide is fixed into sugar using ATP and NADPH.", None, "cc_fix"),
    "cd_mcq": (CD, MT, "How many daughter cells does mitosis make?", "B",
               {"A": "One", "B": "Two", "C": "Four", "D": "Eight"}, "cd_mitosis"),
    "cd_tf": (CD, TF, "Mitosis makes genetically different cells.", "false", None,
              "cd_mitosis"),
    "cd_sa": (CD, SA, "Describe the result of mitosis.",
              "Two identical daughter cells.", None, "cd_mitosis"),
    "g_mcq": (G, MT, "What do genes code for?", "A",
              {"A": "Proteins", "B": "Lipids", "C": "Sugars", "D": "Water"}, "g_dna"),
    "g_sa": (G, SA, "What is a gene?", "A section of DNA that codes for a protein.",
             None, "g_dna"),
}

ATTEMPT_TIMES = {
    "a1": datetime(2024, 3, 1, 10, 0, tzinfo=UTC),
    "a2": datetime(2024, 3, 3, 10, 0, tzinfo=UTC),
    "a3": datetime(2024, 3, 6, 10, 0, tzinfo=UTC),
}

# (attempt, question, student answer, score, grader misconceptions,
#  key points missing, evaluation citation chunk)
ANSWERS = [
    # Light Reactions: 3.5 / 9 = 38.8889% (weak); per attempt 0, 40, 76.67.
    ("a1", "lr_mcq", "A", 0.0, [], [], None),
    ("a1", "lr_tf", "true", 0.0, [], [], None),
    ("a1", "lr_sa", "Plants take the oxygen out of carbon dioxide.", 0.0,
     [LR_MISC], [LR_KP_WATER, LR_KP_ATP], "lr_water"),
    ("a2", "lr_mcq", "B", 1.0, [], [], None),
    ("a2", "lr_tf", "true", 0.0, [], [], None),
    ("a2", "lr_sa", "The oxygen comes from carbon dioxide and light makes ATP.", 0.2,
     [LR_MISC], [LR_KP_WATER], "lr_water"),
    ("a3", "lr_mcq", "B", 1.0, [], [], None),
    ("a3", "lr_tf", "false", 1.0, [], [], None),
    ("a3", "lr_sa", "Water is split to release oxygen.", 0.3, [], [LR_KP_ATP], "lr_atp"),
    # Calvin Cycle: 3.6 / 9 = 40% exactly (weak boundary).
    ("a1", "cc_mcq", "C", 1.0, [], [], None),
    ("a1", "cc_tf", "false", 1.0, [], [], None),
    ("a1", "cc_sa", "Sugar is made in the stroma.", 0.4, [], [CC_KP_FIX], "cc_fix"),
    ("a2", "cc_mcq", "A", 0.0, [], [], None),
    ("a2", "cc_tf", "true", 0.0, [], [], None),
    ("a2", "cc_sa", "It releases the oxygen taken from carbon dioxide.", 0.2,
     [CC_MISC], [CC_KP_FIX], "cc_fix"),
    ("a3", "cc_mcq", "A", 0.0, [], [], None),
    ("a3", "cc_tf", "false", 1.0, [], [], None),
    ("a3", "cc_sa", "Oxygen from carbon dioxide is released.", 0.0,
     [CC_MISC], [CC_KP_FIX], "cc_fix"),
    # Cell Division: 4.26 / 6 = 71% exactly (strong boundary).
    ("a1", "cd_mcq", "B", 1.0, [], [], None),
    ("a1", "cd_tf", "true", 0.0, [], [], None),
    ("a1", "cd_sa", "Two cells.", 0.5, [], ["identical"], "cd_mitosis"),
    ("a2", "cd_mcq", "B", 1.0, [], [], None),
    ("a2", "cd_tf", "false", 1.0, [], [], None),
    ("a2", "cd_sa", "Two daughter cells that are the same.", 0.76, [], [], "cd_mitosis"),
    # Genetics: 1.41 / 2 = 70.5% (medium, just under strong).
    ("a3", "g_mcq", "A", 1.0, [], [], None),
    ("a3", "g_sa", "Part of DNA.", 0.41, [], ["codes for a protein"], "g_dna"),
]

B_MARKER = "zebrafish"
B_ANSWER = "B-SECRET answer about carbon dioxide"


@dataclass
class Seeded:
    user_a: uuid.UUID
    topics: dict[str, uuid.UUID]
    chunks: dict[str, uuid.UUID]
    questions: dict[str, uuid.UUID]
    attempts: dict[str, uuid.UUID]
    answers: dict[tuple[str, str], uuid.UUID]  # (attempt, question) -> answer id
    b_ids: set[str] = field(default_factory=set)  # every id of user B's rows

    def topic_chunks(self, topic: str) -> set[str]:
        return {str(self.chunks[k]) for k, (_, _, t, _) in CHUNKS.items() if t == topic}

    def answer_ids(self, topic: str, errors_only: bool = False) -> set[str]:
        return {str(self.answers[(a, q)]) for a, q, _, s, *_ in ANSWERS
                if QUESTIONS[q][0] == topic and (not errors_only or s < 1.0)}


def _citation(marker: int, chunk: ContentChunk, doc: Document) -> dict:
    return {"marker": marker, "chunk_id": str(chunk.id), "document_id": str(doc.id),
            "file_name": doc.file_name, "chunk_index": chunk.chunk_index,
            "snippet": chunk.content[:80], "relevance_score": 0.9,
            "metadata": {"document_type": "notes"}}


def _chunk(doc: Document, index: int, body: str) -> ContentChunk:
    return ContentChunk(id=uuid.uuid4(), document_id=doc.id, chunk_index=index, content=body,
                        content_hash=hashlib.sha256(body.encode()).hexdigest(),
                        token_count=len(body.split()))


def _document(user: User, name: str) -> Document:
    return Document(id=uuid.uuid4(), user_id=user.id, file_name=name, file_path=f"k/{name}",
                    file_size=1, mime_type="application/pdf", document_type=DocumentType.NOTES)


async def _seed_user_b(env: Env, embedder: HashingEmbeddingModel) -> set[str]:
    """User B: same topic names, overlapping notes, wrong answers."""
    db = env.session
    b = User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io", password_hash="x",
             full_name="B")
    db.add(b)
    await db.flush()
    doc = _document(b, "b-notes.pdf")
    db.add(doc)
    await db.flush()
    parent = Topic(id=uuid.uuid4(), user_id=b.id, name="Photosynthesis")
    db.add(parent)
    await db.flush()
    light = Topic(id=uuid.uuid4(), user_id=b.id, name="Light Reactions",
                  parent_topic_id=parent.id, hierarchy_level=2)
    calvin = Topic(id=uuid.uuid4(), user_id=b.id, name="Calvin Cycle",
                   parent_topic_id=parent.id, hierarchy_level=2)
    chunk = _chunk(doc, 0, f"{B_MARKER} notes: in the light reactions water is split and "
                           "the oxygen released by plants comes from water.")
    db.add_all([light, calvin, chunk])
    await db.flush()
    db.add_all([TopicContentMapping(topic_id=t.id, chunk_id=chunk.id, confidence_score=1.0,
                                    mapping_method=MappingMethod.SEMANTIC)
                for t in (light, calvin)])
    (vec,) = await embedder.embed_documents([chunk.content])
    await env.store.upsert([VectorRecord(chunk.id, vec)], model_name=embedder.model_name)
    questions = [Question(
        id=uuid.uuid4(), user_id=b.id, topic_id=t.id, question_type=SA,
        difficulty=DifficultyLevel.MEDIUM, question_text=f"{B_MARKER} question on {t.name}",
        correct_answer="water", model_answer="water", explanation=f"{B_MARKER} explanation",
        source_chunks=[str(chunk.id)], citations=[_citation(1, chunk, doc)])
        for t in (light, calvin)]
    db.add_all(questions)
    await db.flush()
    quiz = Quiz(id=uuid.uuid4(), user_id=b.id, title="B quiz", configuration={},
                question_ids=[str(q.id) for q in questions])
    db.add(quiz)
    await db.flush()
    ids = {str(x) for x in (b.id, doc.id, parent.id, light.id, calvin.id, chunk.id, quiz.id)}
    ids |= {str(q.id) for q in questions}
    for key, at in ATTEMPT_TIMES.items():
        attempt = QuizAttempt(id=uuid.uuid4(), quiz_id=quiz.id, user_id=b.id, started_at=at,
                              completed_at=at, status=AttemptStatus.COMPLETED)
        db.add(attempt)
        await db.flush()
        answers = [Answer(
            id=uuid.uuid4(), attempt_id=attempt.id, question_id=q.id,
            student_answer=B_ANSWER, evaluation_score=0.0, evaluation_feedback=B_MARKER,
            evaluation_citations=[_citation(1, chunk, doc)], evaluated_at=at,
            partial_credit_details={"misconceptions": [LR_MISC],
                                    "key_points_missing": [f"{B_MARKER} point"]})
            for q in questions]
        db.add_all(answers)
        await db.flush()
        ids |= {str(attempt.id)} | {str(a.id) for a in answers}
    return ids


async def _seed(env: Env, embedder: HashingEmbeddingModel) -> Seeded:
    db = env.session
    a = User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io", password_hash="x",
             full_name="A")
    db.add(a)
    await db.flush()
    docs = {name: _document(a, name) for name in (NOTES, CELLS)}
    db.add_all(docs.values())
    await db.flush()

    topics: dict[str, Topic] = {}
    for key in (P, LR, CC, CD, G):  # parent first (FK)
        parent = topics.get(TOPIC_PARENT.get(key, ""))
        topics[key] = Topic(id=uuid.uuid4(), user_id=a.id, name=TOPIC_NAMES[key],
                            parent_topic_id=parent.id if parent else None,
                            hierarchy_level=2 if parent else 1)
        db.add(topics[key])
        await db.flush()

    chunks = {k: _chunk(docs[f], idx, body) for k, (f, idx, _, body) in CHUNKS.items()}
    db.add_all(chunks.values())
    await db.flush()
    db.add_all([TopicContentMapping(topic_id=topics[t].id, chunk_id=chunks[k].id,
                                    confidence_score=0.9, mapping_method=MappingMethod.SEMANTIC)
                for k, (_, _, t, _) in CHUNKS.items()])
    await db.flush()
    vectors = await embedder.embed_documents([c.content for c in chunks.values()])
    await env.store.upsert([VectorRecord(c.id, v) for c, v in zip(chunks.values(), vectors)],
                           model_name=embedder.model_name)

    def doc_of(chunk_key: str) -> Document:
        return docs[CHUNKS[chunk_key][0]]

    questions: dict[str, Question] = {}
    for key, (topic, qtype, text_, correct, options, cited) in QUESTIONS.items():
        questions[key] = Question(
            id=uuid.uuid4(), user_id=a.id, topic_id=topics[topic].id, question_type=qtype,
            difficulty=DifficultyLevel.MEDIUM, question_text=text_, correct_answer=correct,
            options=options, model_answer=correct if qtype is SA else None,
            explanation=f"See the notes on {TOPIC_NAMES[topic]} [1].",
            source_chunks=[str(chunks[cited].id)],
            citations=[_citation(1, chunks[cited], doc_of(cited))])
    db.add_all(questions.values())
    await db.flush()
    quiz = Quiz(id=uuid.uuid4(), user_id=a.id, title="Biology review", configuration={},
                question_ids=[str(q.id) for q in questions.values()])
    db.add(quiz)
    await db.flush()
    attempts = {k: QuizAttempt(id=uuid.uuid4(), quiz_id=quiz.id, user_id=a.id, started_at=at,
                               completed_at=at, status=AttemptStatus.COMPLETED)
                for k, at in ATTEMPT_TIMES.items()}
    db.add_all(attempts.values())
    await db.flush()
    answers: dict[tuple[str, str], Answer] = {}
    for att, q, student, score, misc, missing, cite in ANSWERS:
        answers[(att, q)] = Answer(
            id=uuid.uuid4(), attempt_id=attempts[att].id, question_id=questions[q].id,
            student_answer=student, evaluation_score=score,
            evaluation_feedback="Correct." if score >= 1.0 else "Not quite.",
            evaluation_citations=[_citation(1, chunks[cite], doc_of(cite))] if cite else None,
            evaluation_confidence=0.9, evaluated_at=ATTEMPT_TIMES[att],
            partial_credit_details={"misconceptions": misc, "key_points_missing": missing,
                                    "key_points_present": []},
            metadata_={"evaluation_status": "completed"})
    db.add_all(answers.values())
    await db.flush()

    b_ids = await _seed_user_b(env, embedder)
    return Seeded(user_a=a.id, topics={k: t.id for k, t in topics.items()},
                  chunks={k: c.id for k, c in chunks.items()},
                  questions={k: q.id for k, q in questions.items()},
                  attempts={k: t.id for k, t in attempts.items()},
                  answers={k: v.id for k, v in answers.items()}, b_ids=b_ids)


# --------------------------------------------------------------------------- #
# Content-aware tutor model
# --------------------------------------------------------------------------- #

_ERROR_HEADER_RE = re.compile(r"^Error (\d+) \((\w+), (\w+), score ([0-9.]+)\):$", re.M)
_SOURCE_RE = re.compile(r"\[(\d+)\] Source: [^\n]*\n<chunk>\n(.*?)\n</chunk>", re.S)
_TOPIC_LINE_RE = re.compile(r"^Topic (\d+): <topic>(.*?)</topic>", re.M)
_PATTERN_LINE_RE = re.compile(
    r"^Pattern (\d+) \((\w+), strength [0-9.]+\): <pattern>(.*?)</pattern>$", re.M)

GAP_TEXT = {
    "similar_misconception": "Believes photosynthetic oxygen comes from carbon dioxide.",
    "hierarchy_siblings": "Weak foundation in how photosynthesis works overall.",
    "question_type_weakness": "Cannot yet explain processes in their own words.",
}


def _overlap(target: str, text_: str) -> float:
    wanted = set(_tokens(target))
    return len(wanted & set(_tokens(text_))) / len(wanted) if wanted else 0.0


def _tag(name: str, body: str) -> list[str]:
    return re.findall(rf"<{name}>(.*?)</{name}>", body, re.S)


def parse_errors(user: str) -> list[dict]:
    block = user.split("<errors>\n", 1)[1].split("\n</errors>", 1)[0]
    parts = _ERROR_HEADER_RE.split(block)
    errors = []
    for i in range(1, len(parts), 5):
        number, qtype, _difficulty, score, body = parts[i:i + 5]
        questions = _tag("question", body)
        options: dict[str, str] = {}
        for q in questions[1:]:
            if q.startswith("Options: "):
                for item in q[len("Options: "):].split("; "):
                    k, v = item.split(": ", 1)
                    options[k] = v
        notes = (_tag("grader_notes", body) or [""])[0]
        misc: list[str] = []
        missing: list[str] = []
        for part in notes.split(" | "):
            if part.startswith("Misconceptions noted: "):
                misc = part[len("Misconceptions noted: "):].split("; ")
            elif part.startswith("Key points missing: "):
                missing = part[len("Key points missing: "):].split("; ")
        errors.append({"n": int(number), "type": qtype, "score": float(score),
                       "question": questions[0], "options": options,
                       "student": _tag("student_answer", body)[0],
                       "correct": _tag("correct_answer", body)[0],
                       "misc": misc, "missing": missing})
    return errors


class TutorChatModel:
    """Answers the misconception and synthesis prompts from their content.

    Misconception prompt: one finding per grader misconception (evidence:
    the errors noting it) and one per objective question answered wrong;
    each correction cites the source chunk sharing the most words with the
    correct idea. It also adds a finding with an unknown error number and a
    citation to an unknown source, which validation must drop.

    Synthesis prompt: one gap per pattern, with the topics whose names occur
    in the pattern text, plus a gap citing an unknown pattern.
    """

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.misconception_calls: dict[str, dict] = {}  # topic name -> details
        self.synthesis_calls: list[dict] = []

    async def ainvoke(self, messages, **kwargs):
        system, user = messages[0].content, messages[1].content
        self.prompts += [system, user]
        if system.startswith("You are a tutor diagnosing"):
            return AIMessage(content=json.dumps(self._misconceptions(user)))
        if system.startswith("You are a tutor looking at"):
            return AIMessage(content=json.dumps(self._synthesis(user)))
        raise AssertionError(f"unexpected prompt: {system[:60]}")

    def _misconceptions(self, user: str) -> dict:
        topic = _tag("topic", user)[0]
        errors = parse_errors(user)
        sources = {int(n): body for n, body in _SOURCE_RE.findall(user)}
        cited: dict[str, str] = {}

        def finding(description: str, errs: list[dict], target: str, severity: str,
                    confidence: float) -> dict:
            best = max(sorted(sources), key=lambda n: _overlap(target, sources[n])) \
                if sources else None
            if best is not None:
                cited[description] = sources[best]
            marker = f" [{best}]" if best else ""
            return {"description": description, "evidence": [e["n"] for e in errs],
                    "severity": severity,
                    "correction": f"{sources.get(best, 'See notes.')[:80]}{marker} [42]",
                    "citations": ([best] if best else []) + [42], "confidence": confidence}

        items = []
        by_misc: dict[str, list[dict]] = defaultdict(list)
        for e in errors:
            for m in e["misc"]:
                by_misc[m].append(e)
        for text_, errs in by_misc.items():
            target = " ".join([text_] + [k for e in errs for k in e["missing"]])
            items.append(finding(text_, errs, target, "high" if len(errs) > 1 else "medium",
                                 0.85))
        by_question: dict[str, list[dict]] = defaultdict(list)
        for e in errors:
            if e["type"] in ("multiple_choice", "true_false"):
                by_question[e["question"]].append(e)
        for question, errs in by_question.items():
            e = errs[0]
            correct = e["options"].get(e["correct"].upper(), e["correct"])
            items.append(finding(f"Misremembers the fact tested by: {question}", errs,
                                 f"{question} {correct}", "medium", 0.6))
        items.append({"description": "Invented finding", "evidence": [99],
                      "severity": "high", "correction": "x", "citations": [1],
                      "confidence": 0.9})
        self.misconception_calls[topic] = {"errors": errors, "sources": sources,
                                           "cited": cited}
        return {"misconceptions": items}

    def _synthesis(self, user: str) -> dict:
        topics = {int(n): name for n, name in _TOPIC_LINE_RE.findall(user)}
        patterns = [(int(n), kind, desc) for n, kind, desc in _PATTERN_LINE_RE.findall(user)]
        gaps = [{"description": GAP_TEXT.get(kind, f"Shared gap: {kind}"),
                 "explanation": f"Pattern {n}: {desc}",
                 "topics": [i for i, name in topics.items() if name in desc],
                 "patterns": [n], "confidence": 0.8}
                for n, kind, desc in patterns]
        gaps.append({"description": "Unsupported gap", "explanation": "none",
                     "topics": [1], "patterns": [99], "confidence": 0.9})
        self.synthesis_calls.append({"topics": topics, "patterns": patterns})
        return {"gaps": gaps}


# --------------------------------------------------------------------------- #
# Independent expectations
# --------------------------------------------------------------------------- #


def expected_points(topic: Optional[str]) -> list[float]:
    """Mean score (percent) per attempt, attempts in time order."""
    per: dict[str, list[float]] = defaultdict(list)
    for att, q, _, score, *_ in ANSWERS:
        if topic is None or QUESTIONS[q][0] == topic:
            per[att].append(score)
    return [sum(v) / len(v) * 100 for _, v in sorted(per.items(),
                                                     key=lambda kv: ATTEMPT_TIMES[kv[0]])]


def ols(ys: list[float]) -> tuple[float, float]:
    """Slope and r squared of ys against 0..n-1."""
    n = len(ys)
    mx, my = (n - 1) / 2, sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    slope = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / sxx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (i - mx))) ** 2 for i, y in enumerate(ys))
    return slope, 1 - ss_res / ss_tot


def expected_pct(topic: str) -> float:
    scores = [s for _, q, _, s, *_ in ANSWERS if QUESTIONS[q][0] == topic]
    return sum(scores) / len(scores) * 100


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    state: dict
    payload: dict
    data: Seeded
    llm: Optional[TutorChatModel]


@pytest.fixture
async def seeded(env):
    embedder = HashingEmbeddingModel()
    data = await _seed(env, embedder)
    return env, embedder, data


async def _run(env: Env, embedder, data: Seeded, llm: Optional[TutorChatModel]) -> Run:
    engine = RAGEngine(embedder, env.store, session=env.session)
    deps = GapWorkflowDeps(session=env.session, rag_engine=engine, llm=llm)
    state = await build_gap_analysis_workflow(deps).ainvoke({"user_id": str(data.user_a)})
    assert state.get("error") is None
    return Run(state, build_gap_report_payload(state), data, llm)


@pytest.fixture
async def llm_run(seeded):
    env, embedder, data = seeded
    return await _run(env, embedder, data, TutorChatModel())


@pytest.fixture
async def fallback_run(seeded):
    env, embedder, data = seeded
    return await _run(env, embedder, data, None)


def _topic_entry(run: Run, key: str) -> dict:
    tid = str(run.data.topics[key])
    (entry,) = [t for t in run.payload["topics"] if t["topic_id"] == tid]
    return entry


def _assert_no_user_b(run: Run) -> None:
    dumped = json.dumps(run.payload)
    assert not [i for i in run.data.b_ids if i in dumped]
    assert B_MARKER not in dumped and "B-SECRET" not in dumped
    records = run.state["records"]
    assert {str(r.answer_id) for r in records} == {
        str(v) for v in run.data.answers.values()}
    hierarchy = run.state["topic_hierarchy"]
    assert set(hierarchy) == set(run.data.topics.values())
    if run.llm is not None:
        prompts = "\n".join(run.llm.prompts)
        assert B_MARKER not in prompts and "B-SECRET" not in prompts


def _assert_recommendations(run: Run) -> None:
    data, recs = run.data, run.payload["recommendations"]
    assert recs, "expected recommendations"
    assert [r["id"] for r in recs] == [f"rec-{i}" for i in range(1, len(recs) + 1)]
    scores = [r["priority_score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    for r in recs:
        assert r["reason"].strip() and r["title"].strip()
        label = "high" if r["priority_score"] >= 0.7 else (
            "medium" if r["priority_score"] >= 0.5 else "low")
        assert r["priority"] == label
        assert [c["marker"] for c in r["citations"]] == list(range(1, len(r["citations"]) + 1))
    # Strong topic gets no recommendation.
    assert all(str(data.topics[CD]) not in r["topic_ids"] for r in recs)

    # Req 5.6: review_material with specific sections for each weak topic.
    for key in (LR, CC):
        tid = str(data.topics[key])
        (review,) = [r for r in recs if r["kind"] == "review_material"
                     and r["topic_ids"] == [tid]]
        assert review["citations"]
        assert review["source_origin"] == "cited"
        assert TOPIC_NAMES[key] in review["reason"] and "weak" in review["reason"]
        for c in review["citations"]:
            assert c["chunk_id"] in data.topic_chunks(key)
            assert c["file_name"] == NOTES
            assert f"[{c['marker']}] {NOTES}, section {c['chunk_index'] + 1}" \
                in review["description"]
        assert {c["chunk_id"] for c in review["citations"]} >= {
            str(data.chunks["lr_water" if key == LR else "cc_fix"])}

    # Weak siblings -> revisit the parent, with the parent's mapped section.
    (prereq,) = [r for r in recs if r["kind"] == "revisit_prerequisite"]
    assert prereq["topic_ids"][0] == str(data.topics[P])
    assert set(prereq["topic_ids"][1:]) == {str(data.topics[LR]), str(data.topics[CC])}
    assert str(data.chunks["intro"]) in {c["chunk_id"] for c in prereq["citations"]}
    assert f"{NOTES}, section 1" in prereq["description"]

    # Medium topic without a declining trend: keep practicing.
    (g_rec,) = [r for r in recs if r["topic_ids"] == [str(data.topics[G])]]
    assert g_rec["kind"] == "practice" and "70.5%" in g_rec["reason"]

    # Weak-topic misconception recommendations rank above the medium topic.
    first_g = recs.index(g_rec)
    weak_misc = [i for i, r in enumerate(recs) if r["kind"] == "address_misconception"
                 and len(r["topic_ids"]) == 1]
    assert weak_misc and max(weak_misc) < first_g


def _assert_patterns(run: Run) -> dict[str, dict]:
    data = run.data
    patterns = run.payload["cross_topic_patterns"]
    by_kind = {p["kind"]: p for p in patterns}
    assert set(by_kind) == {"hierarchy_siblings", "similar_misconception",
                            "question_type_weakness"}
    assert [p["index"] for p in patterns] == [1, 2, 3]
    children = {str(data.topics[LR]), str(data.topics[CC])}

    sib = by_kind["hierarchy_siblings"]
    assert set(sib["topic_ids"]) == children
    assert sib["parent_topic_id"] == str(data.topics[P])
    assert sib["parent_topic_name"] == "Photosynthesis"
    assert sib["strength"] == pytest.approx(1.0)

    sim = by_kind["similar_misconception"]
    assert set(sim["topic_ids"]) == children
    assert {e["description"] for e in sim["evidence"]} == {LR_MISC, CC_MISC}
    assert sim["strength"] == pytest.approx(5 / 7, abs=1e-4)  # Jaccard of the two

    qt = by_kind["question_type_weakness"]
    assert qt["key"] == "short_answer" and set(qt["topic_ids"]) == children
    # Gaps to the other types: LR 50 - 16.67, CC 50 - 20 -> mean 31.67 / 50.
    assert qt["strength"] == pytest.approx(((50 - 50 / 3) + 30) / 2 / 50, abs=1e-4)
    strengths = [p["strength"] for p in patterns]
    assert strengths == sorted(strengths, reverse=True)
    return by_kind


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


async def test_topic_scores_and_boundary_classification(llm_run):
    """Req 5.1, 5.3: exact scores; 40% weak, 70.5% medium, 71% strong."""
    run, data, st = llm_run, llm_run.data, llm_run.state
    expected = {LR: 3.5 / 9 * 100, CC: 40.0, CD: 71.0, G: 70.5}
    for key, pct in expected.items():
        perf = st["performances"][data.topics[key]]
        assert perf.score_pct == pytest.approx(pct, abs=1e-4)
        assert perf.score_pct == pytest.approx(expected_pct(key), abs=1e-4)
        assert perf.answered == sum(1 for _, q, *_ in ANSWERS if QUESTIONS[q][0] == key)
        entry = _topic_entry(run, key)
        assert entry["score_pct"] == pytest.approx(pct, abs=1e-4)
        assert {e["answer_id"] for e in entry["evidence"]} == data.answer_ids(key)
        assert entry["explanation"]

    assert st["weak_topic_ids"] == [data.topics[LR], data.topics[CC]]  # ascending score
    assert st["medium_topic_ids"] == [data.topics[G]]
    assert st["strong_topic_ids"] == [data.topics[CD]]
    assert st["insufficient_topic_ids"] == []
    assert data.topics[P] not in st["performances"]  # parent has no answers
    levels = {k: st["performances"][data.topics[k]].level for k in expected}
    assert levels == {LR: TopicLevel.WEAK, CC: TopicLevel.WEAK, CD: TopicLevel.STRONG,
                      G: TopicLevel.MEDIUM}

    lr = st["performances"][data.topics[LR]]
    assert (lr.correct, lr.partial, lr.incorrect) == (3, 2, 4)
    assert lr.by_question_type["short_answer"].score_pct == pytest.approx(50 / 3, abs=1e-4)
    assert lr.attempts == 3

    all_scores = [a[3] for a in ANSWERS]
    assert st["overall_score_pct"] == pytest.approx(
        sum(all_scores) / len(all_scores) * 100, abs=1e-4)
    summary = run.payload["summary"]
    assert (summary["weak"], summary["medium"], summary["strong"]) == (2, 1, 1)
    assert summary["answers"] == len(ANSWERS) and summary["attempts"] == 3


async def test_trends_match_independent_regression(llm_run):
    """Req 5.2: slopes per attempt, directions from slope and r squared."""
    data, st = llm_run.data, llm_run.state
    directions = {}
    for key in (LR, CC, CD, G):
        trend = st["trends"][data.topics[key]]
        ys = expected_points(key)
        assert [p.score_pct for p in trend.points] == pytest.approx(ys, abs=1e-3)
        assert [p.attempt_id for p in trend.points] == [
            data.attempts[a] for a in sorted(
                {a for a, q, *_ in ANSWERS if QUESTIONS[q][0] == key},
                key=ATTEMPT_TIMES.get)]
        if len(ys) < 2:
            assert trend.direction is TrendDirection.INSUFFICIENT_DATA
            directions[key] = trend.direction
            continue
        slope, r2 = ols(ys)
        assert trend.slope == pytest.approx(slope, abs=1e-4)
        assert trend.r_squared == pytest.approx(r2, abs=1e-4)
        assert trend.change == pytest.approx(ys[-1] - ys[0], abs=1e-3)
        directions[key] = trend.direction

    assert directions == {LR: TrendDirection.IMPROVING, CC: TrendDirection.STABLE,
                          CD: TrendDirection.IMPROVING,
                          G: TrendDirection.INSUFFICIENT_DATA}
    lr = st["trends"][data.topics[LR]]
    assert lr.slope == pytest.approx((230 / 3) / 2, abs=1e-4)  # 0 -> 40 -> 76.67
    assert lr.span_days == pytest.approx(5.0)
    cc_slope, cc_r2 = ols(expected_points(CC))
    assert cc_slope < -2 and cc_r2 < 0.5  # falling but too noisy: stable

    overall = st["overall_trend"]
    ys = expected_points(None)
    slope, r2 = ols(ys)
    assert [p.score_pct for p in overall.points] == pytest.approx(ys, abs=1e-3)
    assert overall.slope == pytest.approx(slope, abs=1e-4)
    assert overall.direction is TrendDirection.IMPROVING
    assert llm_run.payload["overall_trend"]["slope"] == pytest.approx(slope, abs=1e-4)


async def test_misconceptions_from_llm_are_grounded_in_user_rows(llm_run):
    """Req 5.4: evidence answer ids and citations to the topic's chunks."""
    run, data, st = llm_run, llm_run.data, llm_run.state
    assert set(st["misconceptions"]) == {data.topics[LR], data.topics[CC]}
    # The tutor saw each weak topic's six errors with grader notes and the
    # topic's two chunks retrieved by the real engine.
    for key in (LR, CC):
        call = run.llm.misconception_calls[TOPIC_NAMES[key]]
        assert len(call["errors"]) == 6
        assert set(call["sources"].values()) == {
            CHUNKS[k][3] for k, v in CHUNKS.items() if v[2] == key}
    lr_call = run.llm.misconception_calls[TOPIC_NAMES[LR]]
    assert sum(1 for e in lr_call["errors"] if e["misc"] == [LR_MISC]) == 2

    expected_misc = {LR: (LR_MISC, "lr_water", ("a1", "a2")),
                     CC: (CC_MISC, "cc_fix", ("a2", "a3"))}
    for key, (misc_text, chunk_key, attempts) in expected_misc.items():
        entry = _topic_entry(run, key)
        items = entry["misconceptions"]
        assert items and all(m["source"] == "llm" for m in items)
        assert "Invented finding" not in {m["description"] for m in items}
        assert len(items) == 3  # grader misconception + MCQ + TF question
        error_ids = data.answer_ids(key, errors_only=True)
        for m in items:
            assert m["topic_id"] == str(data.topics[key])
            assert m["evidence"] and {e["answer_id"] for e in m["evidence"]} <= error_ids
            assert m["citations"], m["description"]
            assert {c["chunk_id"] for c in m["citations"]} <= data.topic_chunks(key)
            assert "[42]" not in m["correction"]
        top = items[0]  # the only finding seen in two errors: high severity
        assert top["description"] == misc_text
        assert top["severity"] == "high" and top["frequency"] == 2
        q = "lr_sa" if key == LR else "cc_sa"
        assert {e["answer_id"] for e in top["evidence"]} == {
            str(data.answers[(a, q)]) for a in attempts}
        assert [c["chunk_id"] for c in top["citations"]] == [str(data.chunks[chunk_key])]
        assert top["confidence"] == pytest.approx(0.85)
        assert re.search(r"\[[12]\]", top["correction"])

    # Non-weak topics are not analysed for misconceptions.
    assert _topic_entry(run, CD)["misconceptions"] is None
    assert _topic_entry(run, G)["misconceptions"] is None


async def test_cross_topic_patterns_and_validated_gaps(llm_run):
    """Req 5.5: siblings, similar misconception, short-answer weakness; gaps
    citing unknown patterns are dropped."""
    run, data = llm_run, llm_run.data
    by_kind = _assert_patterns(run)

    (call,) = run.llm.synthesis_calls
    assert len(call["patterns"]) == 3
    assert set(call["topics"].values()) == {TOPIC_NAMES[k] for k in (LR, CC, CD, G)}

    gaps = run.payload["conceptual_gaps"]
    assert [g["index"] for g in gaps] == [1, 2, 3]
    assert all(g["source"] == "llm" for g in gaps)
    assert "Unsupported gap" not in {g["description"] for g in gaps}
    children = {str(data.topics[LR]), str(data.topics[CC])}
    by_desc = {g["description"]: g for g in gaps}
    assert set(by_desc) == set(GAP_TEXT.values())
    for kind, text_ in GAP_TEXT.items():
        gap = by_desc[text_]
        assert gap["pattern_indices"] == [by_kind[kind]["index"]]
        assert set(gap["topic_ids"]) == children
        assert gap["confidence"] == pytest.approx(0.8)
    assert run.payload["warnings"] == []


async def test_recommendations_name_sections_and_reasons(llm_run):
    """Req 5.6, 11.4: specific sections per weak topic, reasons, ranking."""
    run, data = llm_run, llm_run.data
    _assert_recommendations(run)
    recs = run.payload["recommendations"]
    kinds = {r["kind"] for r in recs}
    assert kinds == {"address_misconception", "review_material", "practice",
                     "revisit_prerequisite"}
    children = {str(data.topics[LR]), str(data.topics[CC])}
    (shared,) = [r for r in recs if r["kind"] == "address_misconception"
                 and set(r["topic_ids"]) == children]
    assert {c["chunk_id"] for c in shared["citations"]} == {
        str(data.chunks["lr_water"]), str(data.chunks["cc_fix"])}
    (practice_gap,) = [r for r in recs if r["kind"] == "practice"
                       and set(r["topic_ids"]) == children]
    assert "short-answer" in practice_gap["title"]
    for key in (LR, CC):
        sources = run.state["topic_sources"][data.topics[key]]
        assert sources.origin == "cited"


async def test_payload_is_json_safe_and_excludes_other_users(llm_run):
    run = llm_run
    payload = run.payload
    assert json.loads(json.dumps(payload)) == payload
    assert payload["user_id"] == str(run.data.user_a)
    assert payload["has_data"] is True
    # Order of first answer: Genetics is only answered in the last attempt.
    order = [t["topic_id"] for t in payload["topics"]]
    assert set(order) == {str(run.data.topics[k]) for k in (LR, CC, CD, G)}
    assert order[-1] == str(run.data.topics[G])
    _assert_no_user_b(run)


async def test_deterministic_fallback_without_llm(fallback_run):
    """No LLM: grader/heuristic misconceptions, pattern gaps, same
    recommendations structure, still user scoped and JSON safe."""
    run, data, st = fallback_run, fallback_run.data, fallback_run.state
    assert st["weak_topic_ids"] == [data.topics[LR], data.topics[CC]]
    assert st["strong_topic_ids"] == [data.topics[CD]]
    assert st["medium_topic_ids"] == [data.topics[G]]

    lr = _topic_entry(run, LR)["misconceptions"]
    cc = _topic_entry(run, CC)["misconceptions"]
    assert {m["source"] for m in lr + cc} <= {"grader", "heuristic"}
    assert {m["description"] for m in lr} == {
        LR_MISC, f"Missing key idea: {LR_KP_WATER}", f"Missing key idea: {LR_KP_ATP}",
        'Repeatedly chose TRUE for "The light reactions release carbon dioxide." '
        "instead of FALSE.",
        "Tends to accept false statements as true."}
    assert {m["description"] for m in cc} == {
        CC_MISC, f"Missing key idea: {CC_KP_FIX}",
        'Repeatedly chose A (Thylakoid membrane) for "Where does the Calvin cycle take '
        'place?" instead of C (Stroma).'}
    assert cc[0]["description"] == f"Missing key idea: {CC_KP_FIX}"  # 3 answers: high
    assert cc[0]["severity"] == "high" and cc[0]["frequency"] == 3
    for key, items in ((LR, lr), (CC, cc)):
        for m in items:
            assert {e["answer_id"] for e in m["evidence"]} <= data.answer_ids(key, True)
            assert {c["chunk_id"] for c in m["citations"]} <= data.topic_chunks(key)
    (lr_misc,) = [m for m in lr if m["description"] == LR_MISC]
    assert {e["answer_id"] for e in lr_misc["evidence"]} == {
        str(data.answers[("a1", "lr_sa")]), str(data.answers[("a2", "lr_sa")])}
    assert [c["chunk_id"] for c in lr_misc["citations"]] == [str(data.chunks["lr_water"])]

    by_kind = _assert_patterns(run)
    gaps = run.payload["conceptual_gaps"]
    assert {g["source"] for g in gaps} == {"pattern"}
    assert sorted(g["pattern_indices"][0] for g in gaps) == sorted(
        p["index"] for p in by_kind.values())
    assert run.payload["warnings"] == []

    _assert_recommendations(run)
    json.loads(json.dumps(run.payload))
    _assert_no_user_b(run)
