"""Tests for explanations and confidence scores (task 26.2, Req 11.1-11.5)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pytest

from backend.ai.explainability import (
    clamp01,
    confidence_level,
    explain_evaluation,
    explain_plan_activity,
    explain_plan_topic,
    explain_question,
    question_confidence,
)
from backend.ai.gap.explanations import (
    classification_confidence,
    explain_recommendation,
    explain_topic_classification,
)
from backend.ai.gap.performance import AnswerRecord, TopicLevel, summarize_topic
from backend.ai.workflows.gap_workflow import topic_payload
from backend.models.quiz import DifficultyLevel, QuestionType

NOW = datetime(2025, 5, 1, tzinfo=timezone.utc)


def citation(score=0.8, name="cells.pdf", index=3):
    return {"document_id": str(uuid.uuid4()), "file_name": name, "chunk_index": index,
            "snippet": "text", "relevance_score": score}


def perf(scores, topic_id=None):
    tid = topic_id or uuid.uuid4()
    records = [
        AnswerRecord(answer_id=uuid.uuid4(), question_id=uuid.uuid4(),
                     attempt_id=uuid.uuid4(), topic_id=tid, score=s,
                     question_type="multiple_choice", difficulty="medium",
                     attempt_at=NOW, answered_at=NOW, topic_name="Cells")
        for s in scores
    ]
    return summarize_topic(tid, records, topic_name="Cells")


# --------------------------------------------------------------------------- #
# Confidence helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value, label", [
    (1.0, "high"), (0.8, "high"), (0.79, "medium"), (0.5, "medium"), (0.49, "low"),
    (0.0, "low"), (None, None), (float("nan"), None), (True, None),
])
def test_confidence_level(value, label):
    assert confidence_level(value) == label


def test_clamp01():
    assert clamp01(1.7) == 1.0 and clamp01(-3) == 0.0 and clamp01("x") is None


def test_question_confidence_is_mean_relevance_and_clamped():
    assert question_confidence([citation(0.6), citation(1.4)]) == 0.8
    assert question_confidence([{"file_name": "a"}, citation(0.5)]) == 0.5
    assert question_confidence([]) is None and question_confidence(None) is None


# --------------------------------------------------------------------------- #
# Why this question (Req 11.1)
# --------------------------------------------------------------------------- #


def test_explain_question_names_sources_and_hides_answers():
    tid = uuid.uuid4()
    result = explain_question(
        question_type=QuestionType.SHORT_ANSWER, difficulty=DifficultyLevel.HARD,
        topic_id=tid, citations=[citation(0.9, "cells.pdf", 12), citation(0.7, "cells.pdf", 12)],
        quiz_config={"topic_ids": ["a", "b"], "proportional_coverage": True,
                     "exclude_seen_questions": True},
    )
    assert "short-answer" in result["summary"] and "hard" in result["summary"]
    assert "cells.pdf (section 12)" in result["summary"]
    assert result["summary"].count("cells.pdf") == 1
    assert result["topic_id"] == str(tid)
    assert len(result["sources"]) == 2
    assert result["confidence"] == 0.8 and result["confidence_label"] == "high"
    assert any("more important" in f for f in result["factors"])
    assert any("already answered" in f for f in result["factors"])
    assert json.loads(json.dumps(result)) == result


def test_explain_question_without_sources_has_no_confidence():
    result = explain_question(question_type="true_false", difficulty="easy",
                              topic_id=None, citations=[], topic_name="Cells")
    assert "No source section" in result["summary"] and '"Cells"' in result["summary"]
    assert result["confidence"] is None and result["confidence_label"] is None
    assert result["topic_id"] is None and result["sources"] == []


# --------------------------------------------------------------------------- #
# Evaluation reasoning (Req 11.2)
# --------------------------------------------------------------------------- #


def test_explain_evaluation_for_short_answer():
    details = {
        "evaluation_method": "semantic_llm", "reasoning": "Covers two of three key points.",
        "key_points_present": ["osmosis"], "key_points_missing": ["tonicity"],
        "misconceptions": ["Water moves to low concentration"], "similarity": 0.9,
        "llm_score": 0.3, "rubric_score": 0.7, "weights": {"similarity": 0.4, "llm": 0.6},
        "context_retrieved": False,
    }
    out = explain_evaluation(details, 0.55)
    assert out["reasoning"] == "Covers two of three key points."
    assert out["confidence_label"] == "medium"
    assert out["key_points_missing"] == ["tonicity"]
    assert out["weights"] == {"similarity": 0.4, "llm": 0.6}
    text = " ".join(out["confidence_factors"])
    assert "differ noticeably" in text and "rubric score differs" in text
    assert "No supporting material" in text


def test_explain_evaluation_exact_match_and_legacy_answers():
    out = explain_evaluation({"evaluation_method": "exact_match", "reasoning": "Matches."}, 1.0)
    assert out["confidence_label"] == "high" and out["method_description"]
    legacy = explain_evaluation(None, None)
    assert legacy["reasoning"] is None and legacy["confidence"] is None
    assert legacy["key_points_present"] == [] and legacy["confidence_factors"] == []


# --------------------------------------------------------------------------- #
# Gap classification and recommendations (Req 11.3-11.5)
# --------------------------------------------------------------------------- #


def test_classification_confidence_grows_with_answers_and_margin():
    few = classification_confidence(TopicLevel.WEAK, 10.0, 1)
    many = classification_confidence(TopicLevel.WEAK, 10.0, 6)
    near_boundary = classification_confidence(TopicLevel.WEAK, 39.0, 6)
    assert 0 < few < many <= 1.0
    assert near_boundary < many
    assert classification_confidence(TopicLevel.INSUFFICIENT_DATA, None, 0) == 0.0
    assert classification_confidence(TopicLevel.STRONG, 100.0, 6) == 1.0


def test_topic_reasoning_explains_the_rule_and_low_data():
    weak = perf([0.0, 0.5])
    reasoning = explain_topic_classification(weak)
    assert weak.level is TopicLevel.WEAK
    assert reasoning["rule"].startswith("weak") and reasoning["answered"] == 2
    assert reasoning["thresholds"]["weak_max_pct"] == 40.0
    assert reasoning["evidence_count"] == 2
    assert any("Only 2 answer" in f for f in reasoning["factors"])
    assert reasoning["confidence_label"] in {"low", "medium", "high"}


def test_topic_payload_carries_confidence_and_reasoning():
    payload = topic_payload(perf([1.0] * 6), None)
    assert payload["level"] == "strong"
    assert payload["confidence"] == 1.0 and payload["confidence_label"] == "high"
    assert payload["reasoning"]["rule"].startswith("strong")
    assert json.loads(json.dumps(payload)) == payload
    empty = topic_payload(perf([]), None)
    assert empty["level"] == "insufficient_data" and empty["confidence"] == 0.0


def test_recommendation_explanation_and_confidence():
    tid = str(uuid.uuid4())
    topics = {tid: {"topic_name": "Cells", "level": "weak", "score_pct": 20.0,
                    "answered": 5, "confidence": 0.8}}
    rec = {"topic_ids": [tid], "reason": "Cells is weak.", "kind": "review_material",
           "priority": "high", "misconceptions": ["Mixes up mitosis and meiosis"],
           "citations": [{"file_name": "cells.pdf"}], "source_origin": "cited"}
    confidence, why = explain_recommendation(rec, topics)
    assert confidence == 0.8 and why["confidence_label"] == "high"
    assert why["summary"] == "Cells is weak."
    assert why["topics"][0]["topic_name"] == "Cells" and why["citation_count"] == 1
    assert any("misconception" in f for f in why["factors"])

    ungrounded, why2 = explain_recommendation({**rec, "citations": []}, topics)
    assert ungrounded == 0.64 and any("less grounded" in f for f in why2["factors"])
    unknown, _ = explain_recommendation({**rec, "topic_ids": [str(uuid.uuid4())]}, topics)
    assert unknown is None


# --------------------------------------------------------------------------- #
# Plans (Req 11.4)
# --------------------------------------------------------------------------- #


def test_explain_plan_topic_and_activity():
    topic = {"topic_name": "Cells", "level": "weak", "score_pct": 25.0, "rank": 1,
             "priority": 0.81, "minutes": 60, "share": 0.5, "prerequisite_ids": ["p"]}
    text = explain_plan_topic(topic, 3)
    assert text.startswith("Cells is weak (average score 25%)")
    assert "priority rank 1 of 3 (priority score 0.81)" in text
    assert "60 minutes of study time (50% of the plan)" in text
    assert "1 prerequisite" in text
    assert explain_plan_topic({}, None) == "This topic."

    review = explain_plan_activity(kind="spaced_review", activity_type="review",
                                   repetition=2, topic_rationale=text)
    assert review.startswith("Review 2 is scheduled") and review.endswith(text)
    study = explain_plan_activity(kind="activity", activity_type="practice")
    assert study == "A practice activity for this topic."
