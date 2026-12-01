"""Deterministic text for cross-topic patterns, conceptual gaps and study
recommendations (task 15.4).

Design: "6. Gap Analyzer Component", the CrossTopicAnalysis ->
LLMSynthesize -> GenerateRecommendations steps of the gap workflow.

No model is called here. All user-facing strings are in ``TEMPLATES`` so
they can be replaced for another language; ``QUESTION_TYPE_LABELS`` and
``DIFFICULTY_LABELS`` name question types and difficulties in text.

Every recommendation has a ``reason`` (Req 11.4: why the material or
activity is suggested) that names the numbers behind it: the topic score,
the misconception frequency, the per-question-type score or the
cross-topic pattern. Source lists use the same "[n] file, section s"
labels as answer feedback (``feedback_templates``); ``n`` is the marker of
the recommendation's own, renumbered citations.

Requirements: 5.5, 5.6, 11.4.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

__all__ = [
    "DIFFICULTY_LABELS",
    "QUESTION_TYPE_LABELS",
    "TEMPLATES",
    "difficulty_label",
    "fmt_pct",
    "join_names",
    "question_type_label",
    "render",
    "source_label",
    "sources_list",
]

QUESTION_TYPE_LABELS: dict[str, str] = {
    "multiple_choice": "multiple-choice",
    "true_false": "true/false",
    "short_answer": "short-answer",
}

DIFFICULTY_LABELS: dict[str, str] = {"easy": "easy", "medium": "medium", "hard": "hard"}

# User-facing text. Replace the values to localize.
TEMPLATES: dict[str, str] = {
    # Generic pieces
    "list_separator": ", ",
    "list_last_separator": " and ",
    "unknown_topic": "this topic",
    "source_section": "{file_name}, section {section}",
    "source_file": "{file_name}",
    "source_unknown": "your uploaded material",
    "source_item": "[{marker}] {source}",
    # Cross-topic patterns (descriptions)
    "pattern_similar_misconception": (
        "A similar misunderstanding appears in {topics}: \"{description}\"."
    ),
    "pattern_question_type_weakness": (
        "{label} questions are weak in {topics} ({score}% on average, against "
        "{other}% for other question types)."
    ),
    "pattern_difficulty_weakness": (
        "{label} questions are weak in {topics} ({score}% on average, against "
        "{other}% for other difficulties)."
    ),
    "pattern_hierarchy_siblings": (
        "{count} subtopics of {parent} are weak: {topics}."
    ),
    "pattern_hierarchy_parent_child": (
        "{parent} is weak, and so are its subtopics {topics}."
    ),
    "pattern_declining_trend": "Scores are falling in {count} topics: {topics}.",
    # Conceptual gaps without the LLM (fallback explanations)
    "gap_similar_misconception": (
        "The same wrong idea shows up in different topics, so it is probably a "
        "misunderstanding of an underlying concept rather than a slip in one topic."
    ),
    "gap_question_type_weakness": (
        "The problem is in how you answer {label} questions, not in one topic: "
        "other question types on the same topics go better."
    ),
    "gap_difficulty_weakness": (
        "{label} questions go wrong across topics while easier ones go better, which "
        "points to gaps in deeper understanding or in applying the ideas."
    ),
    "gap_hierarchy_siblings": (
        "When several subtopics of {parent} are weak, the shared foundation in "
        "{parent} is often the cause."
    ),
    "gap_hierarchy_parent_child": (
        "The gap in {parent} probably carries into its subtopics, which build on it."
    ),
    "gap_declining_trend": (
        "Falling scores in several topics often mean earlier material is being "
        "forgotten; spaced review helps."
    ),
    # Recommendations: titles
    "title_address_misconception": "Correct a misunderstanding in {topic}",
    "title_review_material": "Review the study material for {topic}",
    "title_review_topic": "Review your notes on {topic}",
    "title_practice": "Practice {topic}",
    "title_practice_types": "Practice {types} questions on {topic}",
    "title_keep_practicing": "Keep practicing {topic}",
    "title_take_quiz": "Take a quiz on {topic}",
    "title_get_started": "Take a quiz to find your knowledge gaps",
    # Recommendations: descriptions
    "desc_address_misconception": "Misunderstanding: {description}",
    "desc_correction": "Correct idea: {correction}",
    "desc_review_sections": "Read these sections:\n{sources}",
    "desc_review_topic": (
        "No study material is linked to {topic} yet. Go through your notes on it, "
        "or upload material so specific sections can be suggested."
    ),
    "desc_practice": "Answer about {count} more questions on {topic}.",
    "desc_practice_types": (
        "Answer about {count} more {types} questions on {topic}, and compare your "
        "answers with the model answers."
    ),
    "desc_keep_practicing": "Answer a few more questions on {topic} to make it a strength.",
    "desc_take_quiz": "Answer at least {count} questions on {topic} so it can be assessed.",
    "desc_get_started": (
        "There are no evaluated quiz answers yet. Take a quiz on your materials to see "
        "which topics need work."
    ),
    "title_gap_misconception": "Clear up a misunderstanding shared by {topics}",
    "title_gap_practice": "Practice {label} questions across topics",
    "title_gap_prerequisite": "Revisit {parent} first",
    "title_gap_general": "Plan regular reviews of {topics}",
    "desc_gap_misconception": "{gap} Work through the correct idea once for {topics}.",
    "desc_gap_practice": "{gap} Practice these questions across {topics}.",
    "desc_gap_prerequisite": "{gap} Revisit {parent} before {topics}.",
    "desc_gap_general": "{gap} Plan short, regular reviews of {topics}.",
    # Recommendations: reasons (Req 11.4)
    "reason_misconception": (
        "{frequency} of your answers in {topic} showed this ({severity} severity)."
    ),
    "reason_weak_score": "Your score in {topic} is {score}%, which is weak.",
    "reason_declining": "Your scores in {topic} fell from {first}% to {last}%.",
    "reason_sources_cited": "These sections explain the ideas you missed.",
    "reason_sources_context": "These sections match the questions you got wrong.",
    "reason_sources_search": "These sections are the most relevant to {topic}.",
    "reason_sources_mapped": "These sections are linked to {topic} in your materials.",
    "reason_no_sources": "No study material sections could be found for {topic}.",
    "reason_weak_types": (
        "You scored {details} in {topic}, compared with {score}% overall."
    ),
    "reason_type_detail": "{score}% on {label} questions",
    "reason_practice": "More answered questions on {topic} will show whether it improves.",
    "reason_medium": "Your score in {topic} is {score}%, between weak and strong.",
    "reason_insufficient": "There are not enough evaluated answers in {topic} to assess it.",
    "reason_pattern": "Found across topics: {patterns}",
    "reason_no_data": "No quiz answers have been evaluated yet.",
}


def render(key: str, **values: Any) -> str:
    return TEMPLATES[key].format(**values) if values else TEMPLATES[key]


def fmt_pct(value: Optional[float]) -> str:
    """Percent without needless decimals: 33.3333 -> "33", 72.5 -> "72.5"."""
    if value is None:
        return "?"
    rounded = round(float(value), 1)
    return f"{rounded:g}"


def join_names(names: Iterable[Optional[str]]) -> str:
    items = [n if n else TEMPLATES["unknown_topic"] for n in names]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return TEMPLATES["list_separator"].join(items[:-1]) + TEMPLATES["list_last_separator"] \
        + items[-1]


def question_type_label(value: str) -> str:
    return QUESTION_TYPE_LABELS.get(value, value.replace("_", " "))


def difficulty_label(value: str) -> str:
    return DIFFICULTY_LABELS.get(value, value.replace("_", " "))


def source_label(citation: Mapping[str, Any]) -> str:
    """"file, section s" (``metadata.section``, else chunk index + 1)."""
    file_name = citation.get("file_name")
    metadata = citation.get("metadata") if isinstance(citation.get("metadata"), Mapping) else {}
    section = metadata.get("section") if metadata else None
    if section is None:
        index = citation.get("chunk_index")
        if isinstance(index, int) and not isinstance(index, bool):
            section = index + 1
    if file_name and section is not None:
        return render("source_section", file_name=file_name, section=section)
    if file_name:
        return render("source_file", file_name=file_name)
    return render("source_unknown")


def sources_list(citations: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        render("source_item", marker=c.get("marker", i), source=source_label(c))
        for i, c in enumerate(citations, 1)
    )
