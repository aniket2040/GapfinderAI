"""Tests for study activity generation (task 17.3, Req 6.3)."""

from __future__ import annotations

import random
import uuid
from typing import Optional

import pytest

from backend.ai.plan.activities import (
    MSG_INVALID_REQUEST,
    ORIGIN_MAPPED,
    ORIGIN_NONE,
    ORIGIN_REPORT,
    ActivityConfig,
    activity_to_dict,
    build_activities,
    create_activities,
    get_materials,
    make_activity_nodes,
    materials_from_report,
    split_minutes,
    split_session,
)
from backend.ai.plan.prioritization import (
    PlanTopic,
    PrioritizedTopic,
    TopicAllocation,
    allocate_time,
    prioritize_topics,
)
from backend.models.analytics import ActivityType
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.topic import MappingMethod, TopicContentMapping
from tests.unit.test_gap_performance import Seeder, session  # noqa: F401 - fixture

STUDY, REVIEW, PRACTICE = ActivityType.STUDY, ActivityType.REVIEW, ActivityType.PRACTICE


def alloc(minutes: int, level: str = "weak", name: Optional[str] = "Algebra",
          topic_id: Optional[uuid.UUID] = None, score: float = 20.0) -> TopicAllocation:
    pt = PlanTopic(topic_id=topic_id or uuid.uuid4(), level=level, score_pct=score, name=name)
    p = prioritize_topics([pt])[0]
    return TopicAllocation(topic=p, minutes=minutes, share=1.0)


def cite(marker: int, chunk_id: Optional[str] = None, file_name: str = "notes.pdf") -> dict:
    return {"marker": marker, "chunk_id": chunk_id or str(uuid.uuid4()),
            "document_id": str(uuid.uuid4()), "file_name": file_name, "chunk_index": marker,
            "snippet": "text", "relevance_score": 0.9, "metadata": {}}


class Deps:
    def __init__(self, session=None, activity_config=None) -> None:
        self.session = session
        self.activity_config = activity_config


# --------------------------------------------------------------------------- #
# Minute splitting
# --------------------------------------------------------------------------- #


def test_split_weak_and_medium_mix():
    assert split_minutes(60, "weak") == [(STUDY, 30), (PRACTICE, 18), (REVIEW, 12)]
    assert split_minutes(40, "medium") == [(REVIEW, 20), (PRACTICE, 20)]


def test_short_allocation_drops_activities_but_keeps_one():
    # 30 weak: 15/9/6 -> review dropped -> 19/11 (5/8 vs 3/8 of 30)
    assert split_minutes(30, "weak") == [(STUDY, 19), (PRACTICE, 11)]
    assert split_minutes(12, "weak") == [(STUDY, 12)]
    assert split_minutes(5, "medium") == [(REVIEW, 5)]
    assert split_minutes(0, "weak") == []


def test_split_session_caps_length():
    assert split_session(150, 60) == [50, 50, 50]
    assert split_session(61, 60) == [31, 30]
    assert split_session(60, 60) == [60]
    assert split_session(200, 0) == [200]


def test_config_validation():
    with pytest.raises(ValueError):
        ActivityConfig(weak_shares=())
    with pytest.raises(ValueError):
        ActivityConfig(min_activity_minutes=30, max_activity_minutes=20)
    with pytest.raises(ValueError):
        ActivityConfig(medium_shares=((REVIEW, 0.5), (REVIEW, 0.5)))


def test_activity_minutes_sum_to_allocation_randomized():
    """Activity estimates add up exactly to the topic's allocation, are
    positive and respect the length cap (seeded random sweep)."""
    rng = random.Random(1703)
    for _ in range(500):
        minutes = rng.randint(0, 2000)
        level = rng.choice(["weak", "medium"])
        min_m = rng.randint(0, 30)
        max_m = rng.choice([0, 30, 45, 60, 90])
        if 0 < max_m < min_m:
            max_m = min_m
        cfg = ActivityConfig(min_activity_minutes=min_m, max_activity_minutes=max_m)
        acts = build_activities([alloc(minutes, level)], config=cfg)
        assert sum(a.estimated_minutes for a in acts) == minutes
        assert all(a.estimated_minutes > 0 for a in acts)
        if max_m:
            assert all(a.estimated_minutes <= max_m for a in acts)


# --------------------------------------------------------------------------- #
# Activities
# --------------------------------------------------------------------------- #


def test_build_activities_order_ids_and_content():
    a1, a2, empty = alloc(60, "weak", "Algebra"), alloc(40, "medium", "Geometry"), alloc(0)
    acts = build_activities([a1, a2, empty])
    assert [a.id for a in acts] == [f"act-{i}" for i in range(1, 6)]
    assert [a.order for a in acts] == [1, 2, 3, 4, 5]
    assert [(a.topic_name, a.activity_type, a.estimated_minutes) for a in acts] == [
        ("Algebra", STUDY, 30), ("Algebra", PRACTICE, 18), ("Algebra", REVIEW, 12),
        ("Geometry", REVIEW, 20), ("Geometry", PRACTICE, 20)]
    assert [a.sequence for a in acts] == [1, 2, 3, 1, 2]
    assert "Read your notes on Algebra" in acts[0].description  # no materials
    assert acts[0].title == "Study Algebra" and acts[0].citations == ()
    d = activity_to_dict(acts[0])
    assert d["activity_type"] == "study" and d["topic_id"] == str(a1.topic.topic.topic_id)


def test_long_study_session_split_into_parts_with_citation_groups():
    a = alloc(300, "weak")  # study 150 -> 3 parts of 50
    tid = a.topic.topic.topic_id
    report = {"recommendations": [{"id": "rec-1", "kind": "review_material",
                                   "topic_ids": [str(tid)],
                                   "citations": [cite(i) for i in range(1, 5)]}]}
    mats = {tid: materials_from_report(report, tid)}
    study = [x for x in build_activities([a], mats) if x.activity_type is STUDY]
    assert [(s.part, s.parts, s.estimated_minutes) for s in study] == [
        (1, 3, 50), (2, 3, 50), (3, 3, 50)]
    assert study[0].title == "Study Algebra (part 1 of 3)"
    assert [len(s.citations) for s in study] == [2, 1, 1]  # 4 sections in 3 groups
    assert all(s.citations[0]["marker"] == 1 for s in study)


def test_materials_from_report_review_and_practice():
    a = alloc(60, "weak")
    tid = a.topic.topic.topic_id
    shared = str(uuid.uuid4())
    report = {
        "topics": [{"topic_id": str(tid), "topic_name": "Algebra", "misconceptions": [{
            "description": "Adds exponents when multiplying bases.",
            "correction": "Exponents add only for equal bases [2].",
            "severity": "high", "citations": [cite(2, shared)]}]}],
        "recommendations": [
            {"id": "rec-1", "kind": "review_material", "topic_ids": [str(tid)],
             "citations": [cite(1), cite(2, shared)]},
            {"id": "rec-2", "kind": "practice", "topic_ids": [str(tid)],
             "description": "Practice 5 short answer questions on Algebra."},
            {"id": "rec-3", "kind": "review_material", "topic_ids": [str(uuid.uuid4())],
             "citations": [cite(1)]},
        ],
    }
    mats = materials_from_report(report, tid)
    assert mats.origin == ORIGIN_REPORT and len(mats.citations) == 2  # shared deduplicated
    assert mats.recommendation_ids == ("rec-1", "rec-2")
    acts = {x.activity_type: x for x in build_activities([a], {tid: mats})}
    review = acts[REVIEW]
    assert review.misconceptions == ("Adds exponents when multiplying bases.",)
    assert "Correction: Exponents add only for equal bases [1]." in review.description
    assert [c["chunk_id"] for c in review.citations] == [shared]
    assert acts[PRACTICE].description == "Practice 5 short answer questions on Algebra."
    assert len(acts[STUDY].citations) == 2


def test_materials_from_empty_report():
    mats = materials_from_report({}, uuid.uuid4())
    assert mats.origin == ORIGIN_NONE and mats.citations == () and mats.misconceptions == ()


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


async def _seed_mapped(session, me, topic, n: int = 2):
    doc = Document(id=uuid.uuid4(), user_id=me.id, file_name="bio.pdf", file_path="/x/bio.pdf",
                   file_size=1, mime_type="application/pdf", document_type=DocumentType.NOTES,
                   upload_status=UploadStatus.COMPLETED, metadata_={})
    session.add(doc)
    await session.flush()
    for i in range(n):
        chunk = ContentChunk(id=uuid.uuid4(), document_id=doc.id, chunk_index=i,
                             content=f"Chunk {i}", content_hash=f"{i:064d}", token_count=2,
                             metadata_={"section": f"1.{i}"})
        session.add(chunk)
        await session.flush()
        session.add(TopicContentMapping(id=uuid.uuid4(), topic_id=topic.id, chunk_id=chunk.id,
                                        confidence_score=0.9 - i * 0.1,
                                        mapping_method=MappingMethod.SEMANTIC))
    await session.flush()


async def test_get_materials_uses_mapped_chunks_and_is_user_scoped(session):  # noqa: F811
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    mine, foreign = await s.topic(me, "Cells"), await s.topic(other, "Genes")
    await _seed_mapped(session, me, mine)
    await _seed_mapped(session, other, foreign)
    a_mine = alloc(45, "weak", "Cells", mine.id)
    a_foreign = alloc(30, "medium", "Genes", foreign.id)
    a_zero = alloc(0, "weak", "Zero")
    state = {"user_id": str(me.id), "allocations": [a_mine, a_foreign, a_zero]}
    nodes = make_activity_nodes(Deps(session))
    out = await nodes["get_materials"](state)
    mats = out["materials"]
    assert set(mats) == {mine.id, foreign.id}
    assert mats[mine.id].origin == ORIGIN_MAPPED
    assert [c["metadata"]["section"] for c in mats[mine.id].citations] == ["1.0", "1.1"]
    assert mats[foreign.id].origin == ORIGIN_NONE  # other user's chunks are not visible

    acts = (await nodes["create_activities"]({**state, **out}))["activities"]
    assert sum(a.estimated_minutes for a in acts) == 75
    study = next(a for a in acts if a.activity_type is STUDY)
    assert "bio.pdf, section 1.0" in study.description


async def test_get_materials_report_first_then_mapped(session):  # noqa: F811
    s = Seeder(session)
    me = await s.user()
    topic = await s.topic(me, "Cells")
    await _seed_mapped(session, me, topic)
    report_cite = cite(1, file_name="lecture.pdf")
    gap_report = {"report_data": {"recommendations": [
        {"id": "rec-1", "kind": "review_material", "topic_ids": [str(topic.id)],
         "citations": [report_cite]}]}}
    cfg = ActivityConfig(max_citations=2)
    out = await get_materials({"user_id": me.id, "gap_report": gap_report,
                               "allocations": [alloc(30, "weak", "Cells", topic.id)]},
                              Deps(session, cfg))
    m = out["materials"][topic.id]
    assert m.origin == ORIGIN_REPORT
    assert [c["file_name"] for c in m.citations] == ["lecture.pdf", "bio.pdf"]
    assert [c["marker"] for c in m.citations] == [1, 2]


async def test_nodes_skip_on_error_and_reject_bad_input():
    assert await get_materials({"error": "x"}, Deps()) == {}
    assert await create_activities({"error": "x"}) == {}
    bad = await get_materials({"user_id": "nope", "allocations": []}, Deps())
    assert bad == {"error": MSG_INVALID_REQUEST}
    bad = await create_activities({"allocations": ["not an allocation"]})
    assert bad == {"error": MSG_INVALID_REQUEST}
    out = await get_materials({"user_id": uuid.uuid4(), "allocations": []}, Deps())
    assert out == {"materials": {}}


async def test_end_to_end_with_allocate_time():
    topics = [PlanTopic(uuid.uuid4(), "weak", 10.0, name="A"),
              PlanTopic(uuid.uuid4(), "medium", 60.0, name="B")]
    allocations = allocate_time(prioritize_topics(topics), 120)
    state = {"user_id": uuid.uuid4(), "allocations": allocations}
    state.update(await get_materials(state, Deps()))
    acts = (await create_activities(state))["activities"]
    for al in allocations:
        assert sum(a.estimated_minutes for a in acts
                   if a.topic_id == al.topic.topic.topic_id) == al.minutes
    assert isinstance(allocations[0].topic, PrioritizedTopic)
