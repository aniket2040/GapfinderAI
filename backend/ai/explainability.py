"""Explanations and confidence labels for AI output (task 26.2).

Requirements 11.1 (sources of each question), 11.2 (reasoning behind
evaluations), 11.4 (why a study activity is suggested) and 11.5 (confidence
scores).

Pure functions that turn data the system already stores (question
citations, ``Answer.partial_credit_details``, plan topics) into JSON-safe
explanation objects for API responses. Nothing here calls a model or the
database, and nothing reveals answers: a question explanation names the
topic, type, difficulty and source sections, never the correct answer.

Confidence
----------
``confidence_level`` maps a score to ``high`` (>= 0.8), ``medium`` (>= 0.5)
or ``low``, the same labels the evaluation workflow stores. Confidence of a
generated question is the mean retrieval relevance (clamped to [0, 1]) of the
source sections it cites (``question_confidence``). It is ``None`` when no
citation carries a score.

Gap classification and recommendation confidence live in
``backend.ai.gap.explanations``.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

from backend.ai.prompts.feedback_templates import confidence_label

__all__ = [
    "METHOD_DESCRIPTIONS",
    "clamp01",
    "confidence_level",
    "explain_evaluation",
    "explain_plan_activity",
    "explain_plan_topic",
    "explain_question",
    "question_confidence",
    "source_references",
]

# Retrieval/evaluation method (``evaluation_method``) -> plain-language text.
METHOD_DESCRIPTIONS: Mapping[str, str] = {
    "exact_match": "Graded by comparing your answer with the correct answer.",
    "empty_answer": "No answer was given, so no credit was awarded.",
    "semantic_llm": (
        "Graded by combining the semantic similarity to the model answer with an "
        "AI grade against the rubric."
    ),
    "llm_only": (
        "Graded by an AI grader against the rubric; the similarity check was unavailable."
    ),
    "similarity_only": (
        "Graded by semantic similarity to the model answer; detailed AI grading was "
        "unavailable."
    ),
}

RUBRIC_TOLERANCE = 0.25

_TYPE_LABELS = {
    "multiple_choice": "multiple-choice",
    "short_answer": "short-answer",
    "true_false": "true/false",
}


def clamp01(value: Any) -> Optional[float]:
    """``value`` as a float in [0, 1], or None when it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def confidence_level(confidence: Optional[float]) -> Optional[str]:
    """``high``, ``medium`` or ``low``; None when there is no confidence."""
    value = clamp01(confidence)
    return None if value is None else confidence_label(value)


def _value(item: Any) -> Any:
    return getattr(item, "value", item)


# --------------------------------------------------------------------------- #
# Questions (Req 11.1, 11.5)
# --------------------------------------------------------------------------- #


def source_references(citations: Optional[Iterable[Any]]) -> list[dict[str, Any]]:
    """Source sections of a question: file, section number, relevance."""
    out: list[dict[str, Any]] = []
    for raw in citations or ():
        if not isinstance(raw, Mapping):
            continue
        chunk_index = raw.get("chunk_index")
        file_name = raw.get("file_name")
        document_id = raw.get("document_id")
        out.append(
            {
                "document_id": str(document_id) if document_id else None,
                "file_name": file_name if isinstance(file_name, str) else None,
                "chunk_index": chunk_index if isinstance(chunk_index, int) else None,
                "relevance_score": clamp01(raw.get("relevance_score")),
            }
        )
    return out


def question_confidence(citations: Optional[Iterable[Any]]) -> Optional[float]:
    """Mean retrieval relevance of the cited sections, in [0, 1], or None."""
    scores = [
        s for s in (r["relevance_score"] for r in source_references(citations)) if s is not None
    ]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def _source_phrase(sources: Sequence[Mapping[str, Any]]) -> str:
    names: list[str] = []
    for s in sources:
        label = s.get("file_name") or "an uploaded document"
        if s.get("chunk_index") is not None:
            label = f"{label} (section {s['chunk_index']})"
        if label not in names:
            names.append(label)
    return ", ".join(names)


def explain_question(
    *,
    question_type: Any,
    difficulty: Any,
    topic_id: Any,
    citations: Optional[Iterable[Any]],
    topic_name: Optional[str] = None,
    quiz_config: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Why a question was asked (Req 11.1) and how sure the generator is (11.5).

    ``quiz_config`` is ``Quiz.configuration``; when given, the explanation
    also says how the quiz spread its questions over topics.
    """
    sources = source_references(citations)
    kind = _TYPE_LABELS.get(str(_value(question_type)), str(_value(question_type)))
    level = str(_value(difficulty))
    topic = f'the topic "{topic_name}"' if topic_name else "one of the topics you selected"
    factors = [
        f"Topic: {topic_name or 'selected topic'}.",
        f"Difficulty: {level}.",
        f"Question type: {kind}.",
    ]
    summary = f"This {level} {kind} question checks your knowledge of {topic}."
    if sources:
        summary += f" It was written from your own material: {_source_phrase(sources)}."
        factors.append(f"Based on {len(sources)} source section(s) from your materials.")
    else:
        summary += " No source section is recorded for it."
    config = quiz_config or {}
    topic_ids = config.get("topic_ids")
    if isinstance(topic_ids, list) and len(topic_ids) > 1:
        if config.get("proportional_coverage"):
            factors.append(
                "The quiz gives topics with more important content more questions."
            )
        else:
            factors.append("The quiz spreads its questions evenly over the selected topics.")
    if config.get("exclude_seen_questions"):
        factors.append("Questions you already answered were left out.")
    confidence = question_confidence(citations)
    return {
        "summary": summary,
        "topic_id": None if topic_id is None else str(topic_id),
        "topic_name": topic_name,
        "difficulty": level,
        "question_type": str(_value(question_type)),
        "sources": sources,
        "factors": factors,
        "confidence": confidence,
        "confidence_label": confidence_level(confidence),
        "confidence_basis": (
            "Mean relevance of the cited source sections to the question."
            if confidence is not None
            else None
        ),
    }


# --------------------------------------------------------------------------- #
# Evaluations (Req 11.2, 11.5)
# --------------------------------------------------------------------------- #


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [str(v) for v in value if isinstance(v, (str, int, float)) and str(v).strip()]


def _number(value: Any) -> Optional[float]:
    return clamp01(value)


def explain_evaluation(
    details: Optional[Mapping[str, Any]],
    confidence: Optional[float],
) -> dict[str, Any]:
    """Reasoning behind a correct/incorrect judgment (Req 11.2).

    ``details`` is ``Answer.partial_credit_details`` as stored by the
    evaluation workflow. Missing keys (answers evaluated before this
    feature) give empty values, never errors.
    """
    data: Mapping[str, Any] = details if isinstance(details, Mapping) else {}
    method = data.get("evaluation_method")
    method = method if isinstance(method, str) and method else None
    reasoning = data.get("reasoning")
    reasoning = reasoning if isinstance(reasoning, str) and reasoning.strip() else None
    similarity = _number(data.get("similarity"))
    llm_score = _number(data.get("llm_score"))
    rubric_score = _number(data.get("rubric_score"))
    weights = data.get("weights")

    factors: list[str] = []
    if method in METHOD_DESCRIPTIONS:
        factors.append(METHOD_DESCRIPTIONS[method])
    if method == "semantic_llm" and similarity is not None and llm_score is not None:
        gap = abs(similarity - llm_score)
        factors.append(
            "The similarity check and the AI grade "
            + ("agree closely." if gap <= 0.15 else "differ noticeably, which lowers confidence.")
        )
    if (
        rubric_score is not None
        and llm_score is not None
        and abs(rubric_score - llm_score) > RUBRIC_TOLERANCE
    ):
        factors.append("The rubric score differs from the AI grade, which lowers confidence.")
    if data.get("context_retrieved") is False:
        factors.append("No supporting material was found for grading, which lowers confidence.")

    value = clamp01(confidence)
    return {
        "reasoning": reasoning,
        "method": method,
        "method_description": METHOD_DESCRIPTIONS.get(method or ""),
        "confidence": value,
        "confidence_label": confidence_level(value),
        "confidence_factors": factors,
        "key_points_present": _str_list(data.get("key_points_present")),
        "key_points_missing": _str_list(data.get("key_points_missing")),
        "misconceptions": _str_list(data.get("misconceptions")),
        "similarity": similarity,
        "llm_score": llm_score,
        "rubric_score": rubric_score,
        "weights": dict(weights) if isinstance(weights, Mapping) else None,
    }


# --------------------------------------------------------------------------- #
# Revision plans (Req 11.4)
# --------------------------------------------------------------------------- #


def _number_text(value: Any, digits: int = 2) -> Optional[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    text = f"{float(value):.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def explain_plan_topic(topic: Mapping[str, Any], topic_count: Optional[int] = None) -> str:
    """Why a plan topic is studied, in this order and for this long (Req 11.4).

    ``topic`` is one entry of ``plan_data["topics"]``.
    """
    name = topic.get("topic_name") or "This topic"
    level = topic.get("level")
    score = _number_text(topic.get("score_pct"), 1)
    parts: list[str] = []
    if level and score is not None:
        parts.append(f"{name} is {level} (average score {score}%)")
    elif level:
        parts.append(f"{name} is {level}")
    else:
        parts.append(str(name))
    rank = topic.get("rank")
    if isinstance(rank, int):
        of = f" of {topic_count}" if topic_count else ""
        priority = _number_text(topic.get("priority"))
        text = f"priority rank {rank}{of}"
        if priority is not None:
            text += f" (priority score {priority})"
        parts.append(text)
    minutes = topic.get("minutes")
    if isinstance(minutes, int) and not isinstance(minutes, bool):
        share = topic.get("share")
        pct = _number_text(share * 100, 0) if isinstance(share, (int, float)) else None
        parts.append(
            f"{minutes} minutes of study time" + (f" ({pct}% of the plan)" if pct else "")
        )
    sentence = parts[0]
    if len(parts) > 1:
        sentence += ", giving it " + " and ".join(parts[1:])
    prerequisites = topic.get("prerequisite_ids")
    if isinstance(prerequisites, list) and prerequisites:
        sentence += f". It follows {len(prerequisites)} prerequisite topic(s) in the plan"
    return sentence + "."


def explain_plan_activity(
    *,
    kind: str,
    activity_type: Any,
    repetition: int = 0,
    topic_rationale: Optional[str] = None,
) -> str:
    """Why one study activity or review session is in the plan (Req 11.4)."""
    if kind == "spaced_review":
        lead = (
            f"Review {repetition} is scheduled at a growing interval so what you studied "
            "stays in memory."
            if repetition
            else "A spaced review is scheduled so what you studied stays in memory."
        )
    else:
        lead = f"A {_value(activity_type)} activity for this topic."
    return " ".join(part for part in (lead, topic_rationale) if part)
