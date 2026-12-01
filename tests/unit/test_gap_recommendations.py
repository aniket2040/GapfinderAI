"""Tests for cross-topic analysis, conceptual gaps and recommendations in the
gap workflow (task 15.4, Req 5.5, 5.6, 11.3, 11.4, 4.5).

In-memory SQLite with scripted fakes for the RAG engine and chat model;
workflow scenarios run through both the plain runner and the compiled graph.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional

import pytest
from langchain_core.messages import AIMessage

from backend.ai.gap.performance import PerformanceConfig, aggregate_topic_scores
from backend.ai.gap.recommendations import (
    PATTERN_DECLINING,
    PATTERN_DIFFICULTY,
    PATTERN_PARENT_CHILD,
    PATTERN_QUESTION_TYPE,
    PATTERN_SIBLINGS,
    PATTERN_SIMILAR_MISCONCEPTION,
    REC_ADDRESS_MISCONCEPTION,
    REC_GENERAL,
    REC_PRACTICE,
    REC_REVIEW_MATERIAL,
    REC_REVISIT_PREREQUISITE,
    SOURCE_CITED,
    SOURCE_MAPPED,
    SOURCE_NONE,
    SOURCE_SEARCH,
    RecommendationConfig,
    TopicNode,
    description_tokens,
    find_cross_topic_patterns,
    jaccard,
    priority_label,
    priority_score,
)
from backend.ai.retrieval.types import RetrievedChunk
from backend.ai.workflows.gap_workflow import (
    MSG_SOURCES_UNAVAILABLE,
    MSG_SYNTHESIS_UNAVAILABLE,
    GapWorkflowDeps,
    build_gap_analysis_workflow,
    build_gap_report_payload,
    run_gap_analysis,
)
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.quiz import QuestionType
from backend.models.topic import MappingMethod, TopicContentMapping
from tests.unit.test_evaluation_strategies import FakeChatModel, make_chunk
from tests.unit.test_gap_performance import Seeder, rec, session  # noqa: F401 - fixture
from tests.unit.test_gap_workflow import NOW

CITE = {"marker": 3, "chunk_id": str(uuid.uuid4()), "document_id": str(uuid.uuid4()),
        "file_name": "bio.pdf", "chunk_index": 2, "snippet": "Mitochondria make ATP.",
        "relevance_score": 0.9, "metadata": {}}
CELLS_MISC = "Confuses mitochondria with chloroplasts in energy production"
GENETICS_MISC = "Thinks chloroplasts, not mitochondria, handle energy production"


async def graph_runner(state: dict, deps: GapWorkflowDeps) -> dict:
    return await build_gap_analysis_workflow(deps).ainvoke(state)


RUNNERS = pytest.mark.parametrize("run", [run_gap_analysis, graph_runner],
                                  ids=["plain", "graph"])


class KeyedRAG:
    """Returns ``by_query[query]`` (else nothing); records every call."""

    def __init__(self, by_query: Optional[dict[str, list[RetrievedChunk]]] = None, *,
                 fail: bool = False) -> None:
        self.by_query = by_query or {}
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def retrieve(self, query, user_id, topic_filter=None, top_k=5):
        self.calls.append({"query": query, "user_id": user_id,
                           "topic_filter": topic_filter, "top_k": top_k})
        if self.fail:
            raise RuntimeError("vector store down")
        return list(self.by_query.get(query, []))


class RoutingLLM:
    """Misconception prompts get an empty finding list (so the grader
    fallback is used); synthesis prompts get the scripted replies in order."""

    def __init__(self, *synthesis_replies: Any) -> None:
        self.replies = list(synthesis_replies)
        self.synthesis_calls: list[list[Any]] = []
        self.misconception_calls = 0

    async def ainvoke(self, messages, **kwargs):
        if "diagnosing" in messages[0].content:
            self.misconception_calls += 1
            return AIMessage(content=json.dumps({"misconceptions": []}))
        self.synthesis_calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def deps_for(session, *, rag=None, llm=None, **cfg) -> GapWorkflowDeps:
    return GapWorkflowDeps(session=session, rag_engine=rag, llm=llm, now=lambda: NOW,
                           recommendation_config=RecommendationConfig(**cfg))


async def seed(session, *, mapped: bool = False):
    """Biology (no answers) with children Cells and Genetics, both weak (40%):
    MCQs right on day 0, short answers wrong on days 1 and 2 (declining), with
    a similar grader misconception in each. Cells' short-answer question has a
    stored citation; Genetics has none. Physics is strong. With ``mapped``,
    notes chunks are mapped to Genetics and Biology."""
    s = Seeder(session)
    me = await s.user()
    bio = await s.topic(me, "Biology")
    cells = await s.topic(me, "Cells", parent=bio)
    genetics = await s.topic(me, "Genetics", parent=bio)
    physics = await s.topic(me, "Physics")
    world: dict[str, Any] = dict(me=me, bio=bio, cells=cells, genetics=genetics,
                                 physics=physics)
    qs = {}
    for topic, misc, cites in ((cells, CELLS_MISC, [CITE]), (genetics, GENETICS_MISC, None)):
        qs[topic.id] = dict(
            mcq=[await s.question(me, topic, text=f"{topic.name} MCQ {i}") for i in range(2)],
            sa=[await s.question(me, topic, qtype=QuestionType.SHORT_ANSWER, options=None,
                                 text=f"Explain {topic.name} {i}", correct="ATP",
                                 explanation="Mitochondria produce ATP [3].",
                                 citations=cites) for i in range(2)],
            misc=misc)
    qp = await s.question(me, physics)
    for day in range(3):
        att = await s.attempt(me, day)
        minute = 0
        for topic in (cells, genetics):
            q = qs[topic.id]
            todo = ([(m, 1.0) for m in q["mcq"]] if day == 0
                    else [(q["sa"][0], 0.0)] if day == 1 else [(x, 0.0) for x in q["sa"]])
            for question, score in todo:
                details = {"misconceptions": [q["misc"]]} if score == 0.0 else None
                await s.answer(att, question, score, student_answer="x", details=details,
                               minutes=minute)
                minute += 1
        await s.answer(att, qp, 1.0, minutes=minute)
    if mapped:
        doc = Document(id=uuid.uuid4(), user_id=me.id, file_name="notes.pdf",
                       file_path="/x/notes.pdf", file_size=1, mime_type="application/pdf",
                       document_type=DocumentType.NOTES, upload_status=UploadStatus.COMPLETED,
                       metadata_={})
        session.add(doc)
        await session.flush()
        for i, (topic, conf, meta) in enumerate([(genetics, 0.6, {}),
                                                 (genetics, 0.9, {"section": "2.1"}),
                                                 (bio, 0.8, {})]):
            chunk = ContentChunk(id=uuid.uuid4(), document_id=doc.id, chunk_index=i,
                                 content=f"Chunk {i} text", content_hash=f"{i:064d}",
                                 token_count=3, metadata_=meta)
            session.add(chunk)
            await session.flush()
            session.add(TopicContentMapping(id=uuid.uuid4(), topic_id=topic.id,
                                            chunk_id=chunk.id, confidence_score=conf,
                                            mapping_method=MappingMethod.SEMANTIC))
            world[f"chunk{i}"] = chunk
        await session.flush()
    await session.commit()
    return world


def by_kind(patterns):
    return {p.kind: p for p in patterns}


def recs_of(out, kind, topic_id=None):
    return [r for r in out["recommendations"]
            if r.kind == kind and (topic_id is None or topic_id in r.topic_ids)]


# --------------------------------------------------------------------------- #
# Cross-topic patterns
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_cross_topic_patterns_in_workflow(session, run):
    w = await seed(session)
    out = await run({"user_id": w["me"].id}, deps_for(session))
    assert out.get("error") is None
    assert set(out["weak_topic_ids"]) == {w["cells"].id, w["genetics"].id}
    pats = by_kind(out["cross_topic_patterns"])
    assert set(pats) == {PATTERN_SIMILAR_MISCONCEPTION, PATTERN_QUESTION_TYPE,
                         PATTERN_SIBLINGS, PATTERN_DECLINING}
    pair = {w["cells"].id, w["genetics"].id}

    similar = pats[PATTERN_SIMILAR_MISCONCEPTION]
    assert set(similar.topic_ids) == pair
    assert similar.strength == pytest.approx(4 / 6, abs=1e-4)
    assert {e["description"] for e in similar.evidence} == {CELLS_MISC, GENETICS_MISC}

    qtype = pats[PATTERN_QUESTION_TYPE]
    assert qtype.key == "short_answer" and set(qtype.topic_ids) == pair
    assert qtype.strength == 1.0
    assert "Short-answer questions are weak in" in qtype.description
    assert "0% on average, against 100%" in qtype.description

    sib = pats[PATTERN_SIBLINGS]
    assert sib.parent_topic_id == w["bio"].id and sib.parent_topic_name == "Biology"
    assert sib.strength == 1.0 and "2 subtopics of Biology are weak" in sib.description

    assert set(pats[PATTERN_DECLINING].topic_ids) == pair
    # Ranked by strength, then kind; numbered 1..n
    assert [p.index for p in out["cross_topic_patterns"]] == [1, 2, 3, 4]
    assert out["cross_topic_patterns"][-1].kind == PATTERN_SIMILAR_MISCONCEPTION


@RUNNERS
async def test_similarity_threshold_is_configurable(session, run):
    w = await seed(session)
    out = await run({"user_id": w["me"].id}, deps_for(session, similarity_threshold=0.7))
    assert PATTERN_SIMILAR_MISCONCEPTION not in by_kind(out["cross_topic_patterns"])
    a, b = description_tokens(CELLS_MISC), description_tokens(GENETICS_MISC)
    assert a == {"confuses", "mitochondria", "chloroplasts", "energy", "production"}
    assert jaccard(a, b) == pytest.approx(4 / 6)
    assert jaccard(frozenset(), b) == 0.0


def test_difficulty_and_parent_child_patterns():
    p, c1, c2, other = (uuid.uuid4() for _ in range(4))
    a1, a2 = uuid.uuid4(), uuid.uuid4()
    records = []
    for t in (p, c1):  # hard 0%, easy 100%: weak (2 / 5 = 40%)
        records += [rec(t, a1, 0.0, difficulty="hard", minutes=i) for i in range(3)]
        records += [rec(t, a2, 1.0, difficulty="easy", minutes=5 + i) for i in range(2)]
    records += [rec(other, a1, 0.0, difficulty="hard"), rec(other, a1, 1.0, difficulty="easy")]
    perfs = aggregate_topic_scores(records)
    hierarchy = {p: TopicNode(p, "Algebra", None), c1: TopicNode(c1, "Linear", p),
                 c2: TopicNode(c2, "Quadratic", p), other: TopicNode(other, "Other", None)}
    names = {t: n.name for t, n in hierarchy.items()}
    patterns = find_cross_topic_patterns(
        performances=perfs, trends={}, misconceptions={},
        weak_topic_ids=[p, c1], hierarchy=hierarchy, order=[p, c1, other], names=names,
        perf_cfg=PerformanceConfig())
    pats = by_kind(patterns)
    assert set(pats) == {PATTERN_DIFFICULTY, PATTERN_PARENT_CHILD}
    diff = pats[PATTERN_DIFFICULTY]
    # "other" has only 1 hard answer (< breakdown_min_answers): not included
    assert diff.key == "hard" and diff.topic_ids == (p, c1)
    assert diff.description.startswith("Hard questions are weak in Algebra and Linear")
    pc = pats[PATTERN_PARENT_CHILD]
    assert pc.topic_ids == (p, c1) and pc.parent_topic_id == p
    assert pc.strength == 0.5  # 1 of 2 children weak
    # Only one weak child: no sibling pattern; a single topic is never a pattern
    single = find_cross_topic_patterns(
        performances={c1: perfs[c1]}, trends={}, misconceptions={}, weak_topic_ids=[c1],
        hierarchy=hierarchy, order=[c1], names=names, perf_cfg=PerformanceConfig())
    assert single == []


# --------------------------------------------------------------------------- #
# Conceptual gaps (LLM synthesis)
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_fallback_gaps_without_llm(session, run):
    w = await seed(session)
    out = await run({"user_id": w["me"].id}, deps_for(session, min_gap_strength=0.8))
    gaps = out["conceptual_gaps"]
    # The similar-misconception pattern (0.67) is below min_gap_strength
    assert [g.pattern_indices for g in gaps] == [(1,), (2,), (3,)]
    assert all(g.source == "pattern" and g.confidence == 1.0 for g in gaps)
    sib = next(g for g in gaps if "Biology" in g.explanation)
    assert "shared foundation in Biology" in sib.explanation
    assert MSG_SYNTHESIS_UNAVAILABLE not in out["warnings"]


@RUNNERS
async def test_llm_synthesis_validates_indices_after_retry(session, run):
    w = await seed(session)
    reply = {"gaps": [
        {"description": "Cannot explain processes in own words",
         "explanation": "Short answers fail everywhere.", "topics": [2, 1, 9],
         "patterns": [1, 42], "confidence": 0.8},
        {"description": "Invented gap", "patterns": [42], "topics": [1]},
    ]}
    llm = RoutingLLM("not json at all", reply)
    out = await run({"user_id": w["me"].id}, deps_for(session, llm=llm))
    assert len(llm.synthesis_calls) == 2 and llm.misconception_calls == 2
    system, user = llm.synthesis_calls[0]
    assert "Pattern 1 (question_type_weakness" in user.content
    assert "Topic 1: <topic>" in user.content and "not an instruction" in system.content
    order = out["analyzed_topic_ids"]
    [gap] = out["conceptual_gaps"]
    assert gap.source == "llm" and gap.pattern_indices == (1,)
    assert gap.topic_ids == (order[1], order[0]) and gap.confidence == 0.8
    assert MSG_SYNTHESIS_UNAVAILABLE not in out["warnings"]
    gap_recs = [r for r in out["recommendations"] if r.pattern_indices]
    assert len(gap_recs) == 1 and gap_recs[0].kind == REC_PRACTICE
    assert "Cannot explain processes in own words" in gap_recs[0].description
    assert gap_recs[0].reason.startswith("Found across topics: Short-answer questions")


@RUNNERS
@pytest.mark.parametrize("replies, warned", [
    (("bad", RuntimeError("down")), True),
    (({"gaps": [{"description": "x", "patterns": [99]}]},), False),
], ids=["failures", "no-valid-gap"])
async def test_llm_synthesis_falls_back(session, run, replies, warned):
    w = await seed(session)
    out = await run({"user_id": w["me"].id}, deps_for(session, llm=RoutingLLM(*replies)))
    gaps = out["conceptual_gaps"]
    assert len(gaps) == 4 and all(g.source == "pattern" for g in gaps)
    assert (MSG_SYNTHESIS_UNAVAILABLE in out["warnings"]) is warned


# --------------------------------------------------------------------------- #
# Recommendations
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_recommendations_rank_kinds_reasons_and_citations(session, run):
    w = await seed(session, mapped=True)
    out = await run({"user_id": w["me"].id}, deps_for(session))
    recs = out["recommendations"]
    assert [r.id for r in recs] == [f"rec-{i}" for i in range(1, len(recs) + 1)]
    scores = [r.priority_score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(r.reason for r in recs)  # Req 11.4
    assert not recs_of(out, REC_PRACTICE, w["physics"].id)  # strong topics: none

    # Misconceptions first: weak topic 40% (deficit 0.6), high severity
    top = recs[0]
    assert top.kind == REC_ADDRESS_MISCONCEPTION and top.topic_ids == (w["cells"].id,)
    assert top.priority_score == pytest.approx(0.4 + 0.24 + 0.2) and top.priority == "high"
    assert top.reason == ("3 of your answers in Cells showed this (high severity). "
                          "Your score in Cells is 40%, which is weak.")
    # Citation renumbered 3 -> 1, correction marker rewritten
    assert [c["marker"] for c in top.citations] == [1]
    assert top.citations[0]["chunk_id"] == CITE["chunk_id"]
    assert "Correct idea: Mitochondria produce ATP [1]." in top.description
    assert "[1] bio.pdf, section 3" in top.description

    [cells_review] = recs_of(out, REC_REVIEW_MATERIAL, w["cells"].id)
    assert cells_review.source_origin == SOURCE_CITED
    assert cells_review.priority_score == pytest.approx(0.34 + 0.24 + 0.2)
    assert "These sections explain the ideas you missed." in cells_review.reason

    [practice] = [r for r in recs_of(out, REC_PRACTICE, w["cells"].id) if not r.pattern_indices]
    assert practice.title == "Practice short-answer questions on Cells"
    assert "0% on short-answer questions in Cells, compared with 40% overall" in practice.reason
    assert practice.estimated_minutes == 15

    # Weak siblings and declining trend give gap recommendations
    [prereq] = recs_of(out, REC_REVISIT_PREREQUISITE)
    assert prereq.topic_ids[0] == w["bio"].id and prereq.title == "Revisit Biology first"
    assert prereq.topic_names[0] == "Biology"
    assert [c["chunk_id"] for c in prereq.citations] == [str(w["chunk2"].id)]
    assert prereq.priority_score == pytest.approx(0.36 + 0.24 + 0.2)
    [general] = recs_of(out, REC_GENERAL)
    assert "Scores are falling in 2 topics" in general.reason
    shared = [r for r in recs_of(out, REC_ADDRESS_MISCONCEPTION) if r.pattern_indices]
    assert len(shared) == 1 and set(shared[0].topic_ids) == {w["cells"].id, w["genetics"].id}
    assert shared[0].citations[0]["chunk_id"] == CITE["chunk_id"]


@RUNNERS
async def test_sources_from_rag_search_when_no_citations(session, run):
    w = await seed(session)
    chunk = make_chunk("Genes are units of heredity.", 4, 0.7)
    rag = KeyedRAG({"Genetics": [chunk]})
    out = await run({"user_id": w["me"].id}, deps_for(session, rag=rag, max_citations=2))
    search = [c for c in rag.calls if c["query"] == "Genetics"]
    assert search == [{"query": "Genetics", "user_id": w["me"].id,
                       "topic_filter": [w["genetics"].id], "top_k": 2}]
    assert out["topic_sources"][w["cells"].id].origin == SOURCE_CITED
    [review] = recs_of(out, REC_REVIEW_MATERIAL, w["genetics"].id)
    assert review.source_origin == SOURCE_SEARCH
    assert review.citations[0]["chunk_id"] == str(chunk.chunk_id)
    assert "[1] bio.pdf, section 5" in review.description
    assert "most relevant to Genetics" in review.reason
    # Biology: search found nothing and nothing is mapped
    assert out["topic_sources"][w["bio"].id].origin == SOURCE_NONE


@RUNNERS
async def test_sources_from_mapped_documents(session, run):
    w = await seed(session, mapped=True)
    out = await run({"user_id": w["me"].id}, deps_for(session, rag=KeyedRAG(fail=True)))
    # Context retrieval and both source searches failed (Genetics, Biology)
    assert MSG_SOURCES_UNAVAILABLE.format(count=2) in out["warnings"]
    [review] = recs_of(out, REC_REVIEW_MATERIAL, w["genetics"].id)
    assert review.source_origin == SOURCE_MAPPED
    # Best mapping confidence first; chunk section metadata is used
    assert [c["chunk_id"] for c in review.citations] == [str(w["chunk1"].id),
                                                         str(w["chunk0"].id)]
    assert "[1] notes.pdf, section 2.1\n[2] notes.pdf, section 1" in review.description
    assert "linked to Genetics in your materials" in review.reason


@RUNNERS
async def test_topic_level_review_without_any_material(session, run):
    w = await seed(session)
    out = await run({"user_id": w["me"].id}, deps_for(session))
    [review] = recs_of(out, REC_REVIEW_MATERIAL, w["genetics"].id)
    assert review.source_origin == SOURCE_NONE and review.citations == ()
    assert review.title == "Review your notes on Genetics"
    assert "No study material sections could be found for Genetics." in review.reason


@RUNNERS
async def test_no_weak_topics_recommendations(session, run):
    s = Seeder(session)
    me = await s.user()
    mid, fading, strong, untouched = [await s.topic(me, n) for n in
                                      ("Mid", "Fading", "Strong", "Untouched")]
    qm, qf, qs = [await s.question(me, t) for t in (mid, fading, strong)]
    for day, (m, f) in enumerate([(0.5, 1.0), (0.6, 0.5), (0.5, 0.2)]):
        att = await s.attempt(me, day)
        await s.answer(att, qm, m)
        await s.answer(att, qf, f, minutes=1)
        await s.answer(att, qs, 1.0, minutes=2)
    await session.commit()
    llm = FakeChatModel()  # no replies: any call would fail
    out = await run({"user_id": me.id, "topic_ids": [mid.id, fading.id, strong.id,
                                                     untouched.id]},
                    deps_for(session, llm=llm))
    assert out["weak_topic_ids"] == [] and llm.calls == []
    assert out["cross_topic_patterns"] == [] and out["conceptual_gaps"] == []
    kinds = {(r.kind, r.topic_ids[0]): r for r in out["recommendations"]}
    assert set(kinds) == {(REC_REVIEW_MATERIAL, fading.id), (REC_PRACTICE, mid.id),
                          (REC_PRACTICE, untouched.id)}
    assert kinds[(REC_REVIEW_MATERIAL, fading.id)].reason.startswith(
        "Your scores in Fading fell from 100% to 20%.")
    assert kinds[(REC_PRACTICE, mid.id)].title == "Keep practicing Mid"
    assert kinds[(REC_PRACTICE, untouched.id)].title == "Take a quiz on Untouched"


async def test_no_data_gives_get_started_recommendation(session):
    me = await Seeder(session).user()
    await session.commit()
    out = await run_gap_analysis({"user_id": me.id}, deps_for(session, llm=FakeChatModel()))
    [only] = out["recommendations"]
    assert only.kind == REC_GENERAL and only.priority == "high" and only.topic_ids == ()
    assert out["cross_topic_patterns"] == [] and out["conceptual_gaps"] == []


def test_priority_formula_and_labels():
    assert priority_score(REC_PRACTICE, 0.5, 0.0) == pytest.approx(0.44)
    assert priority_score(REC_ADDRESS_MISCONCEPTION, 1.0, 1.0) == 1.0
    assert [priority_label(v) for v in (0.7, 0.69, 0.5, 0.49)] == [
        "high", "medium", "medium", "low"]
    with pytest.raises(ValueError):
        RecommendationConfig(similarity_threshold=0)


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_payload_includes_patterns_gaps_and_recommendations(session, run):
    w = await seed(session, mapped=True)
    out = await run({"user_id": w["me"].id}, deps_for(session))
    payload = build_gap_report_payload(out)
    assert json.loads(json.dumps(payload)) == payload
    summary = payload["summary"]
    assert summary["cross_topic_patterns"] == 4 and summary["conceptual_gaps"] == 4
    assert summary["recommendations"] == len(out["recommendations"])
    assert summary["high_priority_recommendations"] == sum(
        r.priority == "high" for r in out["recommendations"])
    pattern = payload["cross_topic_patterns"][0]
    assert pattern["index"] == 1 and pattern["kind"] == PATTERN_QUESTION_TYPE
    assert set(pattern["topic_ids"]) == {str(w["cells"].id), str(w["genetics"].id)}
    first = payload["recommendations"][0]
    assert first["id"] == "rec-1" and first["topic_ids"] == [str(w["cells"].id)]
    assert first["citations"][0]["marker"] == 1 and first["reason"]
    assert payload["conceptual_gaps"][0]["pattern_indices"] == [1]
