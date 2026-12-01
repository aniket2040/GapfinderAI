"""Deterministic feedback templates for evaluated answers (task 13.4).

Design: "5. Answer Evaluator Component", tail of the evaluation workflow
(GenFeedback -> RAGCitation -> CalcConfidence -> SaveResult).

No model is called here. The functions turn an ``EvaluationResult`` (plus
the question) into the text shown to the student:

    <headline> <body>

    What to review:            (or "Source material:" for correct answers)
    [1] bio.pdf, section 3
    [2] notes.pdf, section 1

    <low-confidence notice>    (only when the confidence label is "low")

All user-facing strings are in ``TEMPLATES`` so they can be replaced for
another language. Feedback never contains internal details such as the
evaluation method, similarity values or error messages.

Scenarios (``classify_scenario``):

* ``correct`` / ``incorrect``: objective questions (multiple choice, true/
  false). Incorrect feedback names the correct answer (or the true/false
  value and the correction) and repeats the question's explanation.
* ``blank``: no answer was given; shows the correct or model answer.
* ``full_credit`` / ``partial_credit`` / ``low_score``: short answers graded
  by a model. The body is the LLM feedback, followed by the key points
  covered and missing and any misconceptions. ``low_score`` (score below
  ``LOW_SCORE_THRESHOLD``) also shows the model answer.
* ``limited``: short answers scored by similarity only (the LLM grading was
  unavailable); gives the approximate credit and the model answer.

Citation markers
----------------
Body text uses the markers of the result's own citations (``marker`` of
each citation dict): the question's explanation uses the question's
citation markers and the LLM feedback uses the retrieved chunk numbers.
The final citation list is renumbered 1..n (``merge_citations``), and
``compose_feedback`` rewrites the body markers to those numbers and drops
markers that point at no listed citation, so ``[n]`` always refers to the
n-th entry of the saved citations.

Requirements: 4.2, 4.3, 4.5, 11.2, 11.5.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

__all__ = [
    "CONFIDENCE_HIGH",
    "CONFIDENCE_LOW",
    "CONFIDENCE_MEDIUM",
    "LOW_SCORE_THRESHOLD",
    "SCENARIO_BLANK",
    "SCENARIO_CORRECT",
    "SCENARIO_FULL_CREDIT",
    "SCENARIO_INCORRECT",
    "SCENARIO_LIMITED",
    "SCENARIO_LOW_SCORE",
    "SCENARIO_PARTIAL_CREDIT",
    "SCENARIOS",
    "TEMPLATES",
    "build_feedback_body",
    "citation_key",
    "classify_scenario",
    "compose_feedback",
    "confidence_label",
    "merge_citations",
    "remap_markers",
    "review_section",
]

SCENARIO_CORRECT = "correct"
SCENARIO_INCORRECT = "incorrect"
SCENARIO_BLANK = "blank"
SCENARIO_FULL_CREDIT = "full_credit"
SCENARIO_PARTIAL_CREDIT = "partial_credit"
SCENARIO_LOW_SCORE = "low_score"
SCENARIO_LIMITED = "limited"

SCENARIOS = (
    SCENARIO_CORRECT,
    SCENARIO_INCORRECT,
    SCENARIO_BLANK,
    SCENARIO_FULL_CREDIT,
    SCENARIO_PARTIAL_CREDIT,
    SCENARIO_LOW_SCORE,
    SCENARIO_LIMITED,
)

# Short answers scoring below this (and not full credit) are "low_score"
LOW_SCORE_THRESHOLD = 0.4

CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"
CONFIDENCE_HIGH_MIN = 0.8
CONFIDENCE_MEDIUM_MIN = 0.5

# Same values as QuestionType; plain strings keep this module model-free.
_MULTIPLE_CHOICE = "multiple_choice"
_TRUE_FALSE = "true_false"
_OBJECTIVE_TYPES = frozenset({_MULTIPLE_CHOICE, _TRUE_FALSE})

# Same values as answer_evaluator.METHOD_EMPTY_ANSWER / METHOD_SIMILARITY_ONLY
_METHOD_EMPTY_ANSWER = "empty_answer"
_METHOD_SIMILARITY_ONLY = "similarity_only"

# User-facing text. Replace the values to localize.
TEMPLATES: dict[str, str] = {
    "correct": "Correct!",
    "incorrect": "Not quite.",
    "unrecognized_option": "Your answer did not match any of the options.",
    "unrecognized_true_false": "Your answer was not recognised as true or false.",
    "blank": "No answer was given.",
    "correct_answer": "The correct answer is {answer}.",
    "statement_value": "The statement is {value}.",
    "correction": "Correct statement: {correction}",
    "model_answer": "Model answer: {model_answer}",
    "full_credit": "Excellent! Your answer covers everything that was expected.",
    "partial_credit": "Partly correct: you earned {percent}% of the credit.",
    "low_score": "Your answer misses most of what was expected ({percent}% of the credit).",
    "limited": (
        "Your answer was compared with the model answer automatically, so detailed "
        "feedback is not available. You earned about {percent}% of the credit."
    ),
    "covered": "Covered: {items}.",
    "missing": "Missing: {items}.",
    "misconceptions": "Check these points: {items}.",
    "list_separator": "; ",
    "review_heading": "What to review:",
    "sources_heading": "Source material:",
    "review_item": "[{marker}] {source}",
    "source_section": "{file_name}, section {section}",
    "source_file": "{file_name}",
    "source_unknown": "your uploaded material",
    "low_confidence": (
        "Note: this evaluation has low confidence, so the score may not be accurate. "
        "Compare your answer with the sources above or ask your teacher."
    ),
}

_MARKER_RE = re.compile(r"\[\s*(\d{1,4}(?:\s*[,;]\s*\d{1,4})*)\s*\]")


def _t(key: str, **values: Any) -> str:
    return TEMPLATES[key].format(**values) if values else TEMPLATES[key]


def _join(*parts: Optional[str]) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def _items(values: Iterable[Any]) -> str:
    return TEMPLATES["list_separator"].join(str(v).strip() for v in values if str(v).strip())


def _percent(score: float) -> int:
    return int(round(max(0.0, min(1.0, float(score))) * 100))


def _type_value(question_type: Any) -> str:
    return str(getattr(question_type, "value", question_type) or "")


# --------------------------------------------------------------------------- #
# Scenario and body
# --------------------------------------------------------------------------- #


def classify_scenario(question_type: Any, result: Any, student_answer: str) -> str:
    """Feedback scenario for ``result`` (an ``EvaluationResult``)."""
    if result.evaluation_method == _METHOD_EMPTY_ANSWER or not (student_answer or "").strip():
        return SCENARIO_BLANK
    if _type_value(question_type) in _OBJECTIVE_TYPES:
        return SCENARIO_CORRECT if result.is_correct else SCENARIO_INCORRECT
    if result.evaluation_method == _METHOD_SIMILARITY_ONLY:
        return SCENARIO_LIMITED
    if result.is_correct:
        return SCENARIO_FULL_CREDIT
    if result.score >= LOW_SCORE_THRESHOLD:
        return SCENARIO_PARTIAL_CREDIT
    return SCENARIO_LOW_SCORE


def _correct_option_label(question: Any) -> str:
    options = {str(k).upper(): str(v) for k, v in (question.options or {}).items()}
    key = (question.correct_answer or "").strip().upper()
    text = options.get(key, "")
    return f"{key}: {text}" if text else key


def _model_answer(question: Any) -> str:
    return (question.model_answer or question.correct_answer or "").strip()


def _objective_answer_parts(question: Any) -> list[str]:
    """Sentences naming the correct answer of an objective question."""
    if _type_value(question.question_type) == _TRUE_FALSE:
        value = (question.correct_answer or "").strip().lower()
        parts = [_t("statement_value", value=value)]
        correction = (question.metadata_ or {}).get("correction")
        if value == "false" and isinstance(correction, str) and correction.strip():
            parts.append(_t("correction", correction=correction.strip()))
        return parts
    return [_t("correct_answer", answer=_correct_option_label(question))]


def _unrecognized_prefix(question: Any, result: Any) -> Optional[str]:
    details = result.partial_credit_details or {}
    if _type_value(question.question_type) == _TRUE_FALSE:
        if "given_answer" in details and details["given_answer"] is None:
            return _t("unrecognized_true_false")
    elif "selected_option" in details and details["selected_option"] is None:
        return _t("unrecognized_option")
    return None


def build_feedback_body(scenario: str, question: Any, result: Any) -> str:
    """Headline and body for ``scenario`` (markers in the result's namespace)."""
    details = result.partial_credit_details or {}
    explanation = (question.explanation or "").strip()
    objective = _type_value(question.question_type) in _OBJECTIVE_TYPES
    percent = _percent(result.score)
    llm_feedback = (result.feedback or "").strip()
    present = list(details.get("key_points_present") or [])
    missing = list(details.get("key_points_missing") or [])
    misconceptions = list(details.get("misconceptions") or [])

    def lists(*, covered: bool) -> list[str]:
        out = []
        if covered and present:
            out.append(_t("covered", items=_items(present)))
        if missing:
            out.append(_t("missing", items=_items(missing)))
        if misconceptions:
            out.append(_t("misconceptions", items=_items(misconceptions)))
        return out

    if scenario == SCENARIO_CORRECT:
        parts = [_t("correct")]
        if _type_value(question.question_type) == _TRUE_FALSE:
            parts += _objective_answer_parts(question)
        parts.append(explanation)
    elif scenario == SCENARIO_INCORRECT:
        parts = [_unrecognized_prefix(question, result) or _t("incorrect")]
        parts += _objective_answer_parts(question)
        parts.append(explanation)
    elif scenario == SCENARIO_BLANK:
        parts = [_t("blank")]
        if objective:
            parts += _objective_answer_parts(question)
        elif _model_answer(question):
            parts.append(_t("model_answer", model_answer=_model_answer(question)))
        parts.append(explanation)
    elif scenario == SCENARIO_FULL_CREDIT:
        parts = [_t("full_credit"), llm_feedback]
    elif scenario == SCENARIO_PARTIAL_CREDIT:
        parts = [_t("partial_credit", percent=percent), llm_feedback, *lists(covered=True)]
    elif scenario == SCENARIO_LOW_SCORE:
        parts = [_t("low_score", percent=percent), llm_feedback, *lists(covered=False)]
        if _model_answer(question):
            parts.append(_t("model_answer", model_answer=_model_answer(question)))
    elif scenario == SCENARIO_LIMITED:
        parts = [_t("limited", percent=percent)]
        if _model_answer(question):
            parts.append(_t("model_answer", model_answer=_model_answer(question)))
        parts.append(explanation)
    else:
        raise ValueError(f"unknown feedback scenario: {scenario!r}")
    return _join(*parts)


# --------------------------------------------------------------------------- #
# Citations
# --------------------------------------------------------------------------- #


def citation_key(citation: Mapping[str, Any]) -> str:
    """Identity of a citation: its chunk id, else its content without the marker."""
    chunk_id = citation.get("chunk_id")
    if chunk_id:
        return f"chunk:{chunk_id}"
    rest = {k: v for k, v in citation.items() if k != "marker"}
    return "dict:" + json.dumps(rest, sort_keys=True, default=str)


def merge_citations(
    existing: Sequence[Mapping[str, Any]],
    extra: Sequence[Mapping[str, Any]] = (),
    max_total: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Existing citations first, then ``extra``; deduplicated, renumbered 1..n.

    ``max_total`` caps only the additions: existing citations are kept even
    when there are more of them, because the feedback may refer to them.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in existing:
        if not isinstance(c, Mapping):
            continue
        key = citation_key(c)
        if key not in seen:
            seen.add(key)
            out.append(dict(c))
    for c in extra:
        if max_total is not None and len(out) >= max_total:
            break
        key = citation_key(c)
        if key not in seen:
            seen.add(key)
            out.append(dict(c))
    return [{**c, "marker": i} for i, c in enumerate(out, 1)]


def _marker_mapping(
    source: Sequence[Mapping[str, Any]], final: Sequence[Mapping[str, Any]]
) -> dict[int, int]:
    positions: dict[str, int] = {}
    for i, c in enumerate(final, 1):
        positions.setdefault(citation_key(c), i)
    mapping: dict[int, int] = {}
    for c in source:
        if not isinstance(c, Mapping):
            continue
        marker = c.get("marker")
        if isinstance(marker, bool) or not isinstance(marker, int) or marker in mapping:
            continue
        position = positions.get(citation_key(c))
        if position is not None:
            mapping[marker] = position
    return mapping


def remap_markers(text: str, mapping: Mapping[int, int]) -> str:
    """Rewrite ``[n]`` markers with ``mapping``; unmapped markers are removed."""

    def replace(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"\s*[,;]\s*", match.group(1).strip())]
        mapped = list(dict.fromkeys(mapping[n] for n in numbers if n in mapping))
        return "[" + ", ".join(str(n) for n in mapped) + "]" if mapped else ""

    out = _MARKER_RE.sub(replace, text)
    out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def _source_label(citation: Mapping[str, Any]) -> str:
    file_name = citation.get("file_name")
    metadata = citation.get("metadata") if isinstance(citation.get("metadata"), Mapping) else {}
    section = metadata.get("section") if metadata else None
    if section is None:
        index = citation.get("chunk_index")
        if isinstance(index, int) and not isinstance(index, bool):
            section = index + 1
    if file_name and section is not None:
        return _t("source_section", file_name=file_name, section=section)
    if file_name:
        return _t("source_file", file_name=file_name)
    return _t("source_unknown")


def review_section(citations: Sequence[Mapping[str, Any]], scenario: str) -> str:
    """Numbered list of the cited sources ("" when there are none)."""
    if not citations:
        return ""
    heading = _t("sources_heading" if scenario in (SCENARIO_CORRECT, SCENARIO_FULL_CREDIT)
                 else "review_heading")
    lines = [
        _t("review_item", marker=c.get("marker", i), source=_source_label(c))
        for i, c in enumerate(citations, 1)
    ]
    return "\n".join([heading, *lines])


# --------------------------------------------------------------------------- #
# Confidence and composition
# --------------------------------------------------------------------------- #


def confidence_label(confidence: float) -> str:
    """``high`` (>= 0.8), ``medium`` (>= 0.5) or ``low``."""
    value = float(confidence)
    if not math.isfinite(value):
        return CONFIDENCE_LOW
    if value >= CONFIDENCE_HIGH_MIN:
        return CONFIDENCE_HIGH
    if value >= CONFIDENCE_MEDIUM_MIN:
        return CONFIDENCE_MEDIUM
    return CONFIDENCE_LOW


def compose_feedback(
    body: str,
    scenario: str,
    source_citations: Sequence[Mapping[str, Any]],
    citations: Sequence[Mapping[str, Any]],
    confidence: Optional[str] = None,
) -> str:
    """Final feedback: body with renumbered markers, sources, low-confidence notice.

    ``source_citations`` are the citations whose markers ``body`` uses (the
    result's citations); ``citations`` is the final, renumbered list.
    """
    text = remap_markers(body, _marker_mapping(source_citations, citations))
    parts = [text, review_section(citations, scenario)]
    if confidence == CONFIDENCE_LOW:
        parts.append(_t("low_confidence"))
    return "\n\n".join(p for p in parts if p)
