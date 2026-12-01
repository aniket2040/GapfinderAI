"""Error records and misconceptions for weak topics (task 15.3).

Requirements 5.4 (error patterns -> specific misconceptions), 4.5 (grounded
explanations), 11.3 (evidence for findings).

Pipeline (run by the gap workflow nodes)
----------------------------------------
1. ``fetch_error_records``: for each weak topic, the most recent answers
   without full credit (score < 1.0), at most
   ``MisconceptionConfig.max_errors_per_topic`` per topic, with question
   text, options, the student's answer, correct/model answer, explanation,
   grader feedback, grader misconceptions and missed key points. The answer
   ids come from the analysis records (so the time range, completed-only and
   failed-evaluation filters still apply); rows are loaded again with the
   attempt and question owned by the user.
2. Retrieval and LLM analysis (``backend.ai.prompts.gap_prompts``).
3. ``misconceptions_from_llm``: validated LLM findings. Evidence numbers
   outside the topic's error records are dropped, and a finding with no valid
   evidence is dropped. Citation markers (in ``citations`` and in the
   correction text) outside ``1..n`` retrieved chunks are dropped and removed
   from the text. Confidence is the model's value, times
   ``UNGROUNDED_FACTOR`` when the correction cites no source.
4. ``fallback_misconceptions`` (no LLM, LLM failure, or no valid LLM
   finding):

   * grader misconceptions (``partial_credit_details["misconceptions"]``)
     counted across answers (source ``"grader"``);
   * missed rubric key points (``key_points_missing``), as
     "Missing key idea: ..." (source ``"grader"``);
   * ``"heuristic"`` patterns on objective questions: the same wrong option
     chosen on one question in 2+ answers, and 2+ wrong true/false answers
     that all answered the same way ("true" for false statements or the
     reverse).

   Corrections come from the question explanation; citations are the stored
   evaluation (or question) citations of the evidence answers.

Findings are deduplicated by normalised description (lower case,
punctuation removed, whitespace collapsed); merged findings keep the union of
evidence and citations and the highest severity and confidence. They are
sorted by severity (high, medium, low), then frequency (distinct evidence
answers), then confidence, and capped at ``max_misconceptions_per_topic``.
"""

from __future__ import annotations

import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.gap.performance import AnswerRecord
from backend.ai.retrieval.citations import build_citations, extract_citations
from backend.ai.retrieval.types import RetrievedChunk
from backend.models.quiz import Answer, Question, QuizAttempt

_EPS = 1e-9

SOURCE_LLM = "llm"
SOURCE_GRADER = "grader"
SOURCE_HEURISTIC = "heuristic"

SEVERITIES = ("high", "medium", "low")
_SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITIES)}

# Confidence multiplier for an LLM finding whose correction cites no source.
UNGROUNDED_FACTOR = 0.6
MAX_CORRECTION_CHARS = 600
MAX_FALLBACK_CITATIONS = 3


@dataclass(frozen=True)
class MisconceptionConfig:
    """Limits for misconception identification."""

    max_errors_per_topic: int = 10
    rag_top_k: int = 4
    max_query_chars: int = 500
    max_chunk_chars: int = 2_000
    max_misconceptions_per_topic: int = 5
    llm_concurrency: int = 3
    llm_retries: int = 1  # extra attempts after an unparseable reply

    def __post_init__(self) -> None:
        for name in ("max_errors_per_topic", "rag_top_k", "max_query_chars",
                     "max_chunk_chars", "max_misconceptions_per_topic", "llm_concurrency"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.llm_retries < 0:
            raise ValueError("llm_retries must be >= 0")


DEFAULT_MISCONCEPTION_CONFIG = MisconceptionConfig()


@dataclass(frozen=True)
class ErrorRecord:
    """An answer without full credit, with what is needed to explain it.

    ``index`` is the 1-based number used for the record in the LLM prompt
    (``Error 1`` ..), unique within the topic.
    """

    index: int
    answer_id: uuid.UUID
    question_id: uuid.UUID
    attempt_id: uuid.UUID
    topic_id: uuid.UUID
    score: float
    question_type: str
    difficulty: str
    question_text: str
    student_answer: str
    correct_answer: str
    options: Optional[dict[str, Any]] = None
    model_answer: Optional[str] = None
    explanation: Optional[str] = None
    feedback: Optional[str] = None
    grader_misconceptions: tuple[str, ...] = ()
    key_points_missing: tuple[str, ...] = ()
    citations: tuple[dict[str, Any], ...] = ()  # evaluation, else question citations
    answered_at: Optional[datetime] = None


@dataclass(frozen=True)
class MisconceptionEvidence:
    answer_id: uuid.UUID
    question_id: uuid.UUID
    attempt_id: uuid.UUID
    score: float
    question_type: str


@dataclass(frozen=True)
class Misconception:
    topic_id: uuid.UUID
    description: str
    evidence: tuple[MisconceptionEvidence, ...]
    severity: str  # "high" | "medium" | "low"
    correction: str
    citations: tuple[dict[str, Any], ...]
    confidence: float
    source: str  # "llm" | "grader" | "heuristic"
    topic_name: Optional[str] = None

    @property
    def frequency(self) -> int:
        """Distinct answers showing the misconception."""
        return len({e.answer_id for e in self.evidence})


# --------------------------------------------------------------------------- #
# Fetching error records
# --------------------------------------------------------------------------- #


def _value(enum_or_str: object) -> str:
    return getattr(enum_or_str, "value", enum_or_str)  # type: ignore[return-value]


def _str_list(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(v.strip() for v in value if isinstance(v, str) and v.strip()))


def _dict_list(value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict(v) for v in value if isinstance(v, Mapping))


def select_error_answers(
    records: Iterable[AnswerRecord],
    topic_ids: Iterable[uuid.UUID],
    max_per_topic: int,
) -> dict[uuid.UUID, list[AnswerRecord]]:
    """Per topic, the ``max_per_topic`` most recent records with score < 1."""
    wanted = list(dict.fromkeys(topic_ids))
    per: dict[uuid.UUID, list[AnswerRecord]] = defaultdict(list)
    wanted_set = set(wanted)
    for r in records:
        if r.topic_id in wanted_set and r.score < 1.0 - _EPS:
            per[r.topic_id].append(r)
    out: dict[uuid.UUID, list[AnswerRecord]] = {}
    for tid in wanted:
        recent = sorted(per.get(tid, []), key=lambda r: (r.answered_at or r.attempt_at,
                                                         str(r.answer_id)), reverse=True)
        out[tid] = recent[:max_per_topic]
    return out


async def fetch_error_records(
    session: AsyncSession,
    user_id: uuid.UUID,
    records: Iterable[AnswerRecord],
    topic_ids: Iterable[uuid.UUID],
    max_per_topic: int = DEFAULT_MISCONCEPTION_CONFIG.max_errors_per_topic,
) -> dict[uuid.UUID, list[ErrorRecord]]:
    """Error records per topic (most recent first), user scoped.

    Every requested topic is a key; topics without errors map to ``[]``.
    """
    selected = select_error_answers(records, topic_ids, max_per_topic)
    answer_ids = [r.answer_id for rs in selected.values() for r in rs]
    if not answer_ids:
        return {tid: [] for tid in selected}
    stmt = (
        select(
            Answer.id, Answer.student_answer, Answer.evaluation_feedback,
            Answer.evaluation_citations, Answer.partial_credit_details,
            Question.question_text, Question.options, Question.correct_answer,
            Question.model_answer, Question.explanation, Question.citations,
        )
        .join(QuizAttempt, Answer.attempt_id == QuizAttempt.id)
        .join(Question, Answer.question_id == Question.id)
        .where(
            Answer.id.in_(answer_ids),
            QuizAttempt.user_id == user_id,
            Question.user_id == user_id,
        )
    )
    rows = {row.id: row for row in (await session.execute(stmt)).all()}
    out: dict[uuid.UUID, list[ErrorRecord]] = {}
    for tid, recs in selected.items():
        items: list[ErrorRecord] = []
        for r in recs:
            row = rows.get(r.answer_id)
            if row is None:  # not the user's (should not happen) or deleted
                continue
            details = row.partial_credit_details if isinstance(
                row.partial_credit_details, Mapping) else {}
            items.append(
                ErrorRecord(
                    index=len(items) + 1,
                    answer_id=r.answer_id,
                    question_id=r.question_id,
                    attempt_id=r.attempt_id,
                    topic_id=tid,
                    score=r.score,
                    question_type=r.question_type,
                    difficulty=r.difficulty,
                    question_text=row.question_text or "",
                    student_answer=row.student_answer or "",
                    correct_answer=row.correct_answer or "",
                    options=dict(row.options) if isinstance(row.options, Mapping) else None,
                    model_answer=row.model_answer,
                    explanation=row.explanation,
                    feedback=row.evaluation_feedback,
                    grader_misconceptions=_str_list(details.get("misconceptions")),
                    key_points_missing=_str_list(details.get("key_points_missing")),
                    citations=_dict_list(row.evaluation_citations)
                    or _dict_list(row.citations),
                    answered_at=r.answered_at,
                )
            )
        out[tid] = items
    return out


def build_context_query(
    topic_name: Optional[str], errors: Sequence[ErrorRecord], max_chars: int
) -> str:
    """Retrieval query: topic name, missed key points, grader misconceptions,
    then question texts, deduplicated and cut to ``max_chars``."""
    parts: list[str] = []
    if topic_name:
        parts.append(topic_name)
    parts += [kp for e in errors for kp in e.key_points_missing]
    parts += [m for e in errors for m in e.grader_misconceptions]
    parts += [e.question_text for e in errors]
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        p = " ".join(p.split())
        key = p.lower()
        if p and key not in seen:
            seen.add(key)
            out.append(p)
    return " ".join(out)[:max_chars].strip()


# --------------------------------------------------------------------------- #
# Building misconceptions
# --------------------------------------------------------------------------- #


def normalize_description(text: str) -> str:
    text = re.sub(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]", " ", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _evidence(e: ErrorRecord) -> MisconceptionEvidence:
    return MisconceptionEvidence(answer_id=e.answer_id, question_id=e.question_id,
                                 attempt_id=e.attempt_id, score=e.score,
                                 question_type=e.question_type)


def _clamp01(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v != v:
        return 0.0
    return min(1.0, max(0.0, v))


def _citation_dict(c: Any) -> dict[str, Any]:
    return {
        "marker": c.marker, "chunk_id": str(c.chunk_id), "document_id": str(c.document_id),
        "file_name": c.file_name, "chunk_index": c.chunk_index, "snippet": c.snippet,
        "relevance_score": c.relevance_score, "metadata": dict(c.metadata),
    }


def misconceptions_from_llm(
    topic_id: uuid.UUID,
    items: Sequence[Any],
    errors: Sequence[ErrorRecord],
    chunks: Sequence[RetrievedChunk],
    topic_name: Optional[str] = None,
) -> list[Misconception]:
    """Validate LLM findings (``MisconceptionItem``-like objects with
    description, evidence, severity, correction, citations, confidence)."""
    by_index = {e.index: e for e in errors}
    out: list[Misconception] = []
    for item in items:
        evidence = [by_index[i] for i in dict.fromkeys(item.evidence) if i in by_index]
        description = " ".join(str(item.description).split())
        if not evidence or not description:
            continue
        correction = extract_citations(str(item.correction or ""), len(chunks))
        markers = list(dict.fromkeys(
            [n for n in item.citations if 1 <= n <= len(chunks)]
            + list(correction.valid_markers)
        ))
        citations = tuple(_citation_dict(c) for c in build_citations(markers, chunks))
        confidence = _clamp01(item.confidence) * (1.0 if citations else UNGROUNDED_FACTOR)
        severity = item.severity if item.severity in _SEVERITY_RANK else "medium"
        out.append(Misconception(
            topic_id=topic_id, topic_name=topic_name, description=description,
            evidence=tuple(_evidence(e) for e in evidence), severity=severity,
            correction=correction.text[:MAX_CORRECTION_CHARS], citations=citations,
            confidence=round(confidence, 4), source=SOURCE_LLM,
        ))
    return out


def _severity_for(freq: int) -> str:
    return "high" if freq >= 3 else "medium" if freq == 2 else "low"


def _fallback_citations(errors: Sequence[ErrorRecord]) -> tuple[dict[str, Any], ...]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for e in errors:
        for c in e.citations:
            key = str(c.get("chunk_id") or c)
            if key not in seen:
                seen.add(key)
                out.append(dict(c))
    return tuple(out[:MAX_FALLBACK_CITATIONS])


def _fallback_correction(errors: Sequence[ErrorRecord]) -> str:
    for e in errors:
        text = (e.explanation or e.model_answer or "").strip()
        if text:
            return " ".join(text.split())[:MAX_CORRECTION_CHARS]
    return ""


def _make_fallback(
    topic_id: uuid.UUID, topic_name: Optional[str], description: str,
    errors: Sequence[ErrorRecord], source: str, correction: Optional[str] = None,
) -> Misconception:
    freq = len({e.answer_id for e in errors})
    if source == SOURCE_GRADER:
        confidence = min(0.8, 0.5 + 0.1 * (freq - 1))
    else:
        confidence = min(0.7, 0.4 + 0.1 * max(0, freq - 2))
    return Misconception(
        topic_id=topic_id, topic_name=topic_name, description=description,
        evidence=tuple(_evidence(e) for e in errors), severity=_severity_for(freq),
        correction=correction if correction is not None else _fallback_correction(errors),
        citations=_fallback_citations(errors), confidence=round(confidence, 4),
        source=source,
    )


def _option_label(e: ErrorRecord, key: str) -> str:
    text = (e.options or {}).get(key)
    return f"{key} ({text})" if isinstance(text, str) and text.strip() else key


def fallback_misconceptions(
    topic_id: uuid.UUID,
    errors: Sequence[ErrorRecord],
    topic_name: Optional[str] = None,
) -> list[Misconception]:
    """Misconceptions without the LLM (see the module docstring)."""
    out: list[Misconception] = []

    grader: dict[str, tuple[str, list[ErrorRecord]]] = {}
    missing: dict[str, tuple[str, list[ErrorRecord]]] = {}
    for e in errors:
        for text in e.grader_misconceptions:
            key = normalize_description(text)
            if key:
                grader.setdefault(key, (text, []))[1].append(e)
        for text in e.key_points_missing:
            key = normalize_description(text)
            if key:
                missing.setdefault(key, (text, []))[1].append(e)
    for text, errs in grader.values():
        out.append(_make_fallback(topic_id, topic_name, text, errs, SOURCE_GRADER))
    for text, errs in missing.values():
        out.append(_make_fallback(topic_id, topic_name, f"Missing key idea: {text}",
                                  errs, SOURCE_GRADER))

    # Same wrong option on one objective question, answered wrong 2+ times.
    by_choice: dict[tuple[uuid.UUID, str], list[ErrorRecord]] = defaultdict(list)
    for e in errors:
        if e.question_type in ("multiple_choice", "true_false") and e.score <= _EPS:
            choice = e.student_answer.strip().upper()
            if choice and choice != e.correct_answer.strip().upper():
                by_choice[(e.question_id, choice)].append(e)
    for (_qid, choice), errs in by_choice.items():
        if len(errs) < 2:
            continue
        e = errs[0]
        question = " ".join(e.question_text.split())[:200]
        out.append(_make_fallback(
            topic_id, topic_name,
            f"Repeatedly chose {_option_label(e, choice)} for \"{question}\" "
            f"instead of {_option_label(e, e.correct_answer.strip().upper())}.",
            errs, SOURCE_HEURISTIC,
        ))

    # Wrong true/false answers all in the same direction.
    tf = [e for e in errors if e.question_type == "true_false" and e.score <= _EPS]
    answers = {e.student_answer.strip().lower() for e in tf}
    if len(tf) >= 2 and len(answers) == 1 and answers <= {"true", "false"}:
        said = answers.pop()
        description = (
            "Tends to accept false statements as true." if said == "true"
            else "Tends to reject true statements as false."
        )
        out.append(_make_fallback(topic_id, topic_name, description, tf, SOURCE_HEURISTIC))
    return out


def dedupe_and_rank(
    items: Iterable[Misconception], limit: Optional[int] = None
) -> list[Misconception]:
    """Merge findings with the same normalised description, then sort."""
    merged: dict[str, Misconception] = {}
    for m in items:
        key = normalize_description(m.description)
        if not key:
            continue
        prev = merged.get(key)
        if prev is None:
            merged[key] = m
            continue
        evidence = {e.answer_id: e for e in prev.evidence + m.evidence}
        cites: dict[str, dict[str, Any]] = {}
        for c in prev.citations + m.citations:
            cites.setdefault(str(c.get("chunk_id") or c), c)
        merged[key] = replace(
            prev,
            evidence=tuple(evidence.values()),
            severity=min(prev.severity, m.severity, key=lambda s: _SEVERITY_RANK[s]),
            confidence=max(prev.confidence, m.confidence),
            citations=tuple(cites.values()),
            correction=prev.correction or m.correction,
        )
    ranked = sorted(
        merged.values(),
        key=lambda m: (_SEVERITY_RANK[m.severity], -m.frequency, -m.confidence,
                       m.description.lower()),
    )
    return ranked[:limit] if limit is not None else ranked


def misconception_to_dict(m: Misconception) -> dict[str, Any]:
    """JSON-safe form for the report."""
    return {
        "topic_id": str(m.topic_id),
        "topic_name": m.topic_name,
        "description": m.description,
        "frequency": m.frequency,
        "severity": m.severity,
        "correction": m.correction,
        "citations": [dict(c) for c in m.citations],
        "confidence": m.confidence,
        "source": m.source,
        "evidence": [
            {"answer_id": str(e.answer_id), "question_id": str(e.question_id),
             "attempt_id": str(e.attempt_id), "score": e.score,
             "question_type": e.question_type}
            for e in m.evidence
        ],
    }


__all__ = [
    "DEFAULT_MISCONCEPTION_CONFIG",
    "ErrorRecord",
    "Misconception",
    "MisconceptionConfig",
    "MisconceptionEvidence",
    "SOURCE_GRADER",
    "SOURCE_HEURISTIC",
    "SOURCE_LLM",
    "build_context_query",
    "dedupe_and_rank",
    "fallback_misconceptions",
    "fetch_error_records",
    "misconception_to_dict",
    "misconceptions_from_llm",
    "normalize_description",
    "select_error_answers",
]
