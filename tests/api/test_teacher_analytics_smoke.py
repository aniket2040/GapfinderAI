"""Smoke tests for the teacher analytics endpoints (task 22.3, Req 9.1-9.4, 9.6).

Thorough tests belong to task 22.4 (``test_teacher_analytics_endpoints.py``),
which can reuse ``api``, ``Api``, ``code``, ``seed_answers`` and
``enrolled_class`` from this module.
"""

import uuid
from typing import Optional

import httpx

from backend.models.user import User
from tests.api.test_class_endpoints import BASE, Api, api, code  # noqa: F401 (fixture)
from tests.unit.test_gap_performance import Seeder

SUFFIXES = ("analytics", "weak-topics", "reports")


async def seed_answers(api: Api, student_id: uuid.UUID,
                       spec: dict[str, list[float]]) -> None:
    """Evaluated, completed answers per topic name for one student."""
    async with api.factory() as session:
        seed = Seeder(session)
        user = await session.get(User, student_id)
        attempt = await seed.attempt(user, 0)
        for topic_name, scores in spec.items():
            topic = await seed.topic(user, topic_name)
            for score in scores:
                await seed.answer(attempt, await seed.question(user, topic), score)
        await session.commit()


async def enrolled_class(api: Api, specs: list[dict[str, list[float]]]):
    """A teacher with one class and one enrolled student per spec.

    Returns ``(teacher_headers, class_id, students)`` where ``students`` is a
    list of ``(student_id, email, full_name)``.
    """
    _, _, teacher = await api.account("tina", "teacher")
    class_id = (await api.create(teacher)).json()["id"]
    students = []
    for i, spec in enumerate(specs):
        student_id, email, _ = await api.account(f"kid{i}")
        await seed_answers(api, student_id, spec)
        students.append((student_id, email, f"Kid{i}"))
    if students:
        resp = await api.enroll(teacher, class_id,
                                student_ids=[str(s[0]) for s in students])
        assert resp.status_code == 200, resp.text
    return teacher, class_id, students


def url(class_id, suffix: str) -> str:
    return f"{BASE}/{class_id}/{suffix}"


def leaked(resp: httpx.Response, students, *, names: Optional[bool] = True) -> list[str]:
    """Identity strings of ``students`` found in the response body."""
    found = []
    for student_id, email, name in students:
        for value in (str(student_id), email) + ((name,) if names else ()):
            if value in resp.text:
                found.append(value)
    return found


async def test_analytics_overview_is_aggregated_and_private(api: Api):
    teacher, class_id, students = await enrolled_class(
        api, [{"Algebra": [0.9] * 5}, {"Algebra": [0.1] * 5}, {"Algebra": [0.5] * 5}])

    resp = await api.client.get(url(class_id, "analytics"), headers=teacher)
    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"] == "private, no-cache"
    body = resp.json()
    assert body["class_id"] == class_id and body["has_data"] is True
    assert (body["students_enrolled"], body["students_with_data"]) == (3, 3)
    assert body["overall_score_pct"] == 50.0 and body["overall_level"] == "medium"
    topic = body["topics"][0]
    assert topic["topic_key"] == "algebra" and topic["suppressed"] is False
    assert topic["mastery"]["weak"] == 1 and topic["level"] == "medium"
    assert set(body["topic_level_counts"]) == {
        "weak", "medium", "strong", "insufficient_data"}
    assert body["privacy"] == {"min_students_for_topic_stats": 3,
                               "contains_individual_data": False}
    assert body["filters"] == {"topic_ids": None, "since": None, "until": None,
                               "completed_only": False}
    assert leaked(resp, students) == []


async def test_weak_topics_with_misconception_flag(api: Api):
    teacher, class_id, students = await enrolled_class(
        api, [{"Algebra": [0.1] * 5}] * 3)

    resp = await api.client.get(url(class_id, "weak-topics"), headers=teacher)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["include_misconceptions"] is True
    [topic] = body["topics"]
    assert topic["topic_key"] == "algebra" and topic["severity"] == "high"
    assert topic["weak_students"] == 3 and topic["weak_share_pct"] == 100.0
    assert leaked(resp, students) == []

    off = await api.client.get(url(class_id, "weak-topics"), headers=teacher,
                               params={"include_misconceptions": "false"})
    assert off.status_code == 200 and off.json()["include_misconceptions"] is False
    assert off.json()["topics"][0]["misconceptions"] == []


async def test_report_separates_flagged_students(api: Api):
    specs = [{"Algebra": [0.9] * 5}] * 4 + [{"Algebra": [0.1] * 5}]
    teacher, class_id, students = await enrolled_class(api, specs)
    weak_student = students[4]

    resp = await api.client.get(url(class_id, "reports"), headers=teacher)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["class_name"] == "Biology" and body["summary"]["flagged_student_count"] == 1
    flagged = body["flagged_students"]
    assert flagged["contains_individual_data"] is True and flagged["evaluated"] is True
    assert [s["student_id"] for s in flagged["students"]] == [str(weak_student[0])]
    assert body["privacy"]["contains_individual_data"] is True
    # Individual data only inside the flagged section
    aggregated = {k: v for k, v in body.items() if k != "flagged_students"}
    assert str(weak_student[0]) not in str(aggregated)
    assert weak_student[1] not in str(aggregated)

    resp = await api.client.get(url(class_id, "reports"), headers=teacher,
                                params={"include_flagged": "false"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["flagged_students"] is None and body["include_flagged"] is False
    assert body["summary"]["flagged_student_count"] == 1
    assert body["privacy"]["contains_individual_data"] is False
    assert leaked(resp, students) == []


async def test_filters_are_echoed_and_validated(api: Api):
    teacher, class_id, _ = await enrolled_class(api, [{"Algebra": [0.5] * 5}])
    topic_id = str(uuid.uuid4())

    resp = await api.client.get(url(class_id, "analytics"), headers=teacher, params={
        "topic_ids": [topic_id], "since": "2024-01-01T00:00:00Z",
        "until": "2024-02-01T00:00:00", "completed_only": "true"})
    assert resp.status_code == 200, resp.text
    echo = resp.json()["filters"]
    assert echo["topic_ids"] == [topic_id] and echo["completed_only"] is True
    assert echo["since"] and echo["until"]
    assert resp.json()["topics"] == []  # unknown topic id: empty result

    for suffix in SUFFIXES:
        bad = await api.client.get(url(class_id, suffix), headers=teacher, params={
            "since": "2024-02-01T00:00:00Z", "until": "2024-01-01T00:00:00Z"})
        assert bad.status_code == 422 and code(bad) == "INVALID_CLASS_REQUEST", suffix
        many = await api.client.get(url(class_id, suffix), headers=teacher, params={
            "topic_ids": [str(uuid.uuid4()) for _ in range(51)]})
        assert many.status_code == 422 and code(many) == "INVALID_CLASS_REQUEST", suffix


async def test_permissions_and_ownership(api: Api):
    teacher, class_id, _ = await enrolled_class(api, [{"Algebra": [0.5] * 5}])
    _, _, student = await api.account("sam")
    _, _, intruder = await api.account("tom", "teacher")

    for suffix in SUFFIXES:
        assert (await api.client.get(url(class_id, suffix))).status_code == 401
        resp = await api.client.get(url(class_id, suffix), headers=student)
        assert resp.status_code == 403, suffix
        foreign = await api.client.get(url(class_id, suffix), headers=intruder)
        missing = await api.client.get(url(uuid.uuid4(), suffix), headers=intruder)
        assert foreign.status_code == 404 and code(foreign) == "CLASS_NOT_FOUND", suffix
        assert foreign.json() == missing.json()
        assert (await api.client.get(url("not-a-uuid", suffix),
                                     headers=teacher)).status_code == 422


async def test_unavailable_gives_503_with_retry_after(api: Api, monkeypatch):
    from backend.services.class_analytics_service import (
        ClassAnalyticsService,
        ClassUnavailableError,
    )

    teacher, class_id, _ = await enrolled_class(api, [])

    async def fail(self, *args, **kwargs):
        raise ClassUnavailableError("Try later.", retryable=True)

    for method in ("aggregate_class_performance", "identify_common_weak_topics",
                   "generate_class_report"):
        monkeypatch.setattr(ClassAnalyticsService, method, fail)
    for suffix in SUFFIXES:
        resp = await api.client.get(url(class_id, suffix), headers=teacher)
        assert resp.status_code == 503 and code(resp) == "CLASS_UNAVAILABLE", suffix
        assert resp.headers["retry-after"] == "30"
