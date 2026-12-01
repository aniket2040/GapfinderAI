"""API tests for the teacher analytics endpoints (task 22.4, Req 9.1-9.4).

Everything here goes through HTTP (real app and auth, in-memory database).
The service logic itself is covered by ``tests/unit/test_class_analytics_service.py``
and the basic flows by ``test_teacher_analytics_smoke.py``; these tests pin
down the exact values seen through the API, the privacy rules, the filters
and the error mapping. Expected numbers are derived by hand in the comments.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

import pytest
from sqlalchemy import text

from backend.models.quiz import AttemptStatus
from backend.models.user import User
from backend.services.class_analytics_service import (
    MSG_INTERNAL,
    ClassAnalyticsService,
    ClassNotFoundError,
    ClassUnavailableError,
    InvalidClassRequestError,
)
from tests.api.test_class_endpoints import BASE, Api, api, code  # noqa: F401 (fixture)
from tests.api.test_teacher_analytics_smoke import SUFFIXES, leaked, url
from tests.unit.test_gap_performance import T0, Seeder

COMPLETED, IN_PROGRESS = AttemptStatus.COMPLETED, AttemptStatus.IN_PROGRESS
MIS = "Adds exponents when multiplying bases"
LEVEL_KEYS = {"weak", "medium", "strong", "insufficient_data"}
IDENTITY_KEYS = {"student_id", "student_ids", "email", "full_name", "name"}
METHODS = {"analytics": "aggregate_class_performance",
           "weak-topics": "identify_common_weak_topics",
           "reports": "generate_class_report"}


def mis(*texts: str) -> dict:
    return {"misconceptions": list(texts)}


def when(day: int, minutes: int = 0) -> datetime:
    return T0 + timedelta(days=day, minutes=minutes)


def iso(value: datetime) -> str:
    return value.isoformat()


def instant(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def numbers(obj: Any) -> Iterator[float]:
    """Every number (not bool) anywhere in a JSON value."""
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, list):
        for item in obj:
            yield from numbers(item)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


def all_keys(obj: Any) -> Iterator[str]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from all_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from all_keys(item)


def expect(actual: dict, **expected: Any) -> None:
    """Compare selected fields; floats are approximate (the API rounds to 4 places)."""
    for key, value in expected.items():
        if isinstance(value, dict):
            expect(actual[key], **value)
        elif isinstance(value, float):
            assert actual[key] == pytest.approx(value, abs=1e-4), key
        else:
            assert actual[key] == value, key


def by_key(topics: list[dict]) -> dict[str, dict]:
    return {t["topic_key"]: t for t in topics}


# Distinctive first names: none occurs in any other text of a response
NAMES = ["quillon", "zephyra", "marisol", "thaddeus", "ophelia", "barnaby",
         "cordelia", "fenwick", "gwendolyn", "horatio"]


@dataclass
class Scene:
    """One teacher, one class and helpers to add students with answers.

    Students are ``(student_id, email, full_name)`` tuples, as ``leaked`` expects.
    """

    api: Api
    teacher: dict
    class_id: str
    people: dict[str, tuple] = field(default_factory=dict)
    topics: dict[tuple[uuid.UUID, str], Any] = field(default_factory=dict)

    @property
    def enrolled(self) -> list[tuple]:
        return list(self.people.values())

    async def student(self, name: str, spec: Optional[dict] = None, *, enroll: bool = True,
                      day: int = 0, status: AttemptStatus = COMPLETED) -> tuple:
        student_id, email, _ = await self.api.account(name)
        person = (student_id, email, name.title())
        self.people[name] = person
        if spec:
            await self.answers(student_id, spec, day=day, status=status)
        if enroll:
            await self.enroll(student_id)
        return person

    async def enroll(self, *student_ids: uuid.UUID, class_id: Optional[str] = None) -> None:
        resp = await self.api.enroll(self.teacher, class_id or self.class_id,
                                     student_ids=[str(s) for s in student_ids])
        assert resp.status_code == 200, resp.text

    async def answers(self, student_id: uuid.UUID, spec: dict, *, day: int = 0,
                      status: AttemptStatus = COMPLETED, minutes: int = 0) -> None:
        """One attempt on ``day`` with the answers of ``spec`` (topic name -> entries,
        an entry is a score or ``(score, partial_credit_details)``)."""
        async with self.api.factory() as session:
            seed = Seeder(session)
            user = await session.get(User, student_id)
            attempt = await seed.attempt(user, day, status)
            for topic_name, entries in spec.items():
                topic = self.topics.get((student_id, topic_name))
                if topic is None:
                    topic = await seed.topic(user, topic_name)
                    self.topics[(student_id, topic_name)] = topic
                for entry in entries:
                    score, details = entry if isinstance(entry, tuple) else (entry, None)
                    question = await seed.question(user, topic)
                    await seed.answer(attempt, question, score, details=details,
                                      minutes=minutes)
            await session.commit()

    def topic_id(self, name: str, topic_name: str) -> str:
        return str(self.topics[(self.people[name][0], topic_name)].id)

    async def get(self, suffix: str, headers: Optional[dict] = None, **params: Any):
        return await self.api.client.get(url(self.class_id, suffix),
                                         headers=headers or self.teacher, params=params)

    async def ok(self, suffix: str, **params: Any) -> dict:
        resp = await self.get(suffix, **params)
        assert resp.status_code == 200, resp.text
        assert resp.headers["cache-control"] == "private, no-cache"
        return resp.json()


async def new_scene(api: Api, class_name: str = "Biology", teacher_name: str = "tina") -> Scene:
    _, _, teacher = await api.account(teacher_name, "teacher")
    created = await api.create(teacher, class_name)
    assert created.status_code == 201, created.text
    return Scene(api, teacher, created.json()["id"])


async def cohort(api: Api, specs: list[dict], **kw: Any) -> Scene:
    """A scene with one enrolled student per spec."""
    scene = await new_scene(api, **kw)
    for i, spec in enumerate(specs):
        await scene.student(NAMES[i], spec)
    return scene


async def populated(api: Api) -> Scene:
    """Five enrolled students (one without answers) plus one outsider with answers.

    Algebra (spelled "Algebra", "  algebra ", "ALGEBRA", "Algebra"): student
    scores 20, 30, 10 (weak) and 90. Geometry: 80, 50, 90. Calculus: 30, one
    student only. The outsider's five perfect Algebra answers must be ignored.
    """
    scene = await new_scene(api)
    await scene.student(NAMES[0], {"Algebra": [(0.2, mis(MIS))] * 2,
                                   "Geometry": [0.8, 0.8], "Calculus": [0.3]})
    await scene.student(NAMES[1], {"  algebra ": [(0.3, mis(MIS))] * 2,
                                   "Geometry": [0.5, 0.5]})
    await scene.student(NAMES[2], {"ALGEBRA": [(0.1, mis(MIS))], "Geometry": [0.9]})
    await scene.student(NAMES[3], {"Algebra": [0.9, 0.9]})
    await scene.student(NAMES[4])
    await scene.student(NAMES[5], {"Algebra": [1.0] * 5}, enroll=False)
    return scene
