"""Unit tests for audit logging (Requirements 11.6).

Covers ``AuditService`` entry creation, redaction of credentials, tracking of
AI decisions (model, confidence, processing steps, token usage), the
``@audit_log`` decorator (success and failure recording, exceptions
propagating unchanged) and the guarantee that audit failures never reach the
audited operation.

The session factory is a small in-memory stand-in for the database session;
the persistence and query tests against PostgreSQL are in
``tests/integration/test_audit_logging_integration.py``.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException

from backend.core.audit_context import (
    AuditContextMiddleware,
    client_info_scope,
    current_client_info,
)
from backend.core.config import settings
from backend.core.redaction import REDACTED
from backend.models.audit import AuditLog, AuditLogType, AuditStatus
from backend.services.audit_service import (
    AI_EVENT_TYPES,
    AuditService,
    audit_annotate,
    audit_log,
    audit_step,
    get_audit_service,
    set_audit_service,
)

JWT = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"
)
API_KEY = "sk-abcdefghijklmnopqrstuvwxyz123456"


# --------------------------------------------------------------------------- #
# In-memory stand-in for the database session
# --------------------------------------------------------------------------- #


class FakeSession:
    """Collects committed entries in ``store``; can be told to fail."""

    def __init__(self, store: list[AuditLog], fail_on_commit: bool = False) -> None:
        self.store = store
        self.fail_on_commit = fail_on_commit
        self.pending: list[AuditLog] = []
        self.rolled_back = False
        self.closed = False

    def add(self, obj: AuditLog) -> None:
        self.pending.append(obj)

    async def commit(self) -> None:
        if self.fail_on_commit:
            raise RuntimeError("database is down")
        self.store.extend(self.pending)
        self.pending = []

    async def rollback(self) -> None:
        self.rolled_back = True
        self.pending = []

    async def close(self) -> None:
        self.closed = True


class Recorder:
    """An ``AuditService`` over a ``FakeSession`` factory."""

    def __init__(self, *, fail_on_commit: bool = False, enabled: bool = True) -> None:
        self.entries: list[AuditLog] = []
        self.sessions: list[FakeSession] = []

        async def factory() -> FakeSession:
            session = FakeSession(self.entries, fail_on_commit)
            self.sessions.append(session)
            return session

        self.service = AuditService(factory, enabled=enabled)

    @property
    def last(self) -> AuditLog:
        return self.entries[-1]


@pytest.fixture
def rec() -> Recorder:
    return Recorder()


def _dump(entry: AuditLog) -> str:
    """All JSON and text fields of an entry as one string, for leak checks."""
    return json.dumps(
        [
            entry.event_name,
            entry.description,
            entry.inputs,
            entry.processing_steps,
            entry.outputs,
            entry.confidence_scores,
            entry.token_usage,
        ],
        default=str,
    )


# --------------------------------------------------------------------------- #
# Audit log creation
# --------------------------------------------------------------------------- #


class TestRecord:
    async def test_writes_one_committed_entry_with_all_fields(self, rec):
        user_id, resource_id = uuid.uuid4(), uuid.uuid4()

        entry = await rec.service.record(
            AuditLogType.QUIZ_CREATED,
            "quiz.create",
            user_id=user_id,
            description="Created a quiz",
            component="quiz_generator",
            inputs={"topic": "Calvin Cycle", "count": 5},
            processing_steps=[{"step": "retrieve", "chunks": 4}],
            outputs={"quiz_id": "abc"},
            ai_model_used="gemini-x",
            confidence_scores={"overall": 0.8},
            resource_type="quiz",
            resource_id=resource_id,
            execution_time_ms=42,
            token_usage={"prompt_tokens": 10, "completion_tokens": 5},
            user_ip="10.0.0.1",
            user_agent="pytest",
        )

        assert entry is not None
        assert rec.entries == [entry]
        assert entry.user_id == user_id
        assert entry.event_type is AuditLogType.QUIZ_CREATED
        assert entry.event_name == "quiz.create"
        assert entry.description == "Created a quiz"
        assert entry.component == "quiz_generator"
        assert entry.status == "success"
        assert entry.error_type is None
        assert entry.inputs == {"topic": "Calvin Cycle", "count": 5}
        assert entry.processing_steps == [{"step": "retrieve", "chunks": 4}]
        assert entry.outputs == {"quiz_id": "abc"}
        assert entry.ai_model_used == "gemini-x"
        assert entry.confidence_scores == {"overall": 0.8}
        assert entry.resource_type == "quiz"
        assert entry.resource_id == resource_id
        assert entry.execution_time_ms == "42"
        assert entry.token_usage == {"prompt_tokens": 10, "completion_tokens": 5}
        assert entry.user_ip == "10.0.0.1"
        assert entry.user_agent == "pytest"

    async def test_own_session_is_committed_and_closed(self, rec):
        await rec.service.record(AuditLogType.USER_ACTION, "x")

        (session,) = rec.sessions
        assert session.closed and not session.rolled_back
        assert len(rec.entries) == 1

    async def test_minimal_entry_has_defaults(self, rec):
        entry = await rec.service.record(AuditLogType.USER_LOGIN, "login")

        assert entry.status == "success"
        assert entry.user_id is None
        assert entry.inputs is None and entry.outputs is None
        assert entry.processing_steps is None

    async def test_each_call_gets_its_own_id(self, rec):
        a = await rec.service.record(AuditLogType.USER_ACTION, "a")
        b = await rec.service.record(AuditLogType.USER_ACTION, "b")

        assert a.id != b.id

    async def test_user_id_accepts_string_and_ignores_garbage(self, rec):
        uid = uuid.uuid4()
        as_string = await rec.service.record(AuditLogType.USER_ACTION, "a", user_id=str(uid))
        garbage = await rec.service.record(AuditLogType.USER_ACTION, "b", user_id="not-a-uuid")

        assert as_string.user_id == uid
        assert garbage.user_id is None

    async def test_status_accepts_string_and_enum(self, rec):
        await rec.service.record(AuditLogType.USER_ACTION, "a", status="failure")
        await rec.service.record(AuditLogType.USER_ACTION, "b", status=AuditStatus.FAILURE)

        assert [e.status for e in rec.entries] == ["failure", "failure"]

    async def test_long_values_are_cut_to_column_sizes(self, rec):
        entry = await rec.service.record(
            AuditLogType.USER_ACTION,
            "n" * 400,
            component="c" * 300,
            user_ip="1" * 100,
            user_agent="u" * 900,
        )

        assert len(entry.event_name) == 255
        assert len(entry.component) == 100
        assert len(entry.user_ip) == 45
        assert len(entry.user_agent) == 500

    async def test_non_object_inputs_are_wrapped(self, rec):
        entry = await rec.service.record(AuditLogType.USER_ACTION, "a", inputs=["x", "y"])

        assert entry.inputs == {"value": ["x", "y"]}

    async def test_disabled_service_writes_nothing(self):
        rec = Recorder(enabled=False)

        result = await rec.service.record(AuditLogType.USER_ACTION, "a")

        assert result is None
        assert rec.sessions == [] and rec.entries == []
        assert rec.service.enabled is False

    async def test_record_user_action(self, rec):
        uid = uuid.uuid4()

        entry = await rec.service.record_user_action(
            "profile.update", user_id=uid, inputs={"field": "name"}
        )

        assert entry.event_type is AuditLogType.USER_ACTION
        assert entry.event_name == "profile.update"
        assert entry.user_id == uid
        assert entry.inputs == {"field": "name"}

    async def test_record_resource_access(self, rec):
        uid, rid = uuid.uuid4(), uuid.uuid4()

        entry = await rec.service.record_resource_access(
            "document", rid, user_id=uid, access="download"
        )

        assert entry.event_type is AuditLogType.RESOURCE_ACCESS
        assert entry.event_name == "document.download"
        assert entry.resource_type == "document"
        assert entry.resource_id == rid
        assert entry.user_id == uid

    async def test_resource_access_defaults_to_read(self, rec):
        entry = await rec.service.record_resource_access("quiz")

        assert entry.event_name == "quiz.read"
        assert entry.resource_id is None

    async def test_processing_steps_are_limited(self, rec):
        steps = [{"step": f"s{i}"} for i in range(150)]

        entry = await rec.service.record(AuditLogType.USER_ACTION, "a", processing_steps=steps)

        assert len(entry.processing_steps) == 100


# --------------------------------------------------------------------------- #
# Client information
# --------------------------------------------------------------------------- #


class TestClientInfo:
    async def test_entry_takes_ip_and_agent_from_context(self, rec):
        with client_info_scope("203.0.113.7", "Mozilla/5.0"):
            entry = await rec.service.record(AuditLogType.USER_ACTION, "a")

        assert entry.user_ip == "203.0.113.7"
        assert entry.user_agent == "Mozilla/5.0"

    async def test_explicit_values_win_over_context(self, rec):
        with client_info_scope("203.0.113.7", "Mozilla/5.0"):
            entry = await rec.service.record(
                AuditLogType.USER_ACTION, "a", user_ip="10.1.1.1", user_agent="curl"
            )

        assert (entry.user_ip, entry.user_agent) == ("10.1.1.1", "curl")

    async def test_scope_is_reset_afterwards(self, rec):
        with client_info_scope("203.0.113.7", "x"):
            pass

        assert current_client_info().ip is None
        entry = await rec.service.record(AuditLogType.USER_ACTION, "a")
        assert entry.user_ip is None and entry.user_agent is None

    def test_middleware_exposes_request_client_to_handlers(self):
        seen: dict[str, object] = {}
        app = FastAPI()
        app.add_middleware(AuditContextMiddleware)

        @app.get("/who")
        async def who() -> dict:
            info = current_client_info()
            seen["ip"], seen["agent"] = info.ip, info.user_agent
            return {}

        with TestClient(app, headers={"user-agent": "audit-test"}) as client:
            assert client.get("/who").status_code == 200

        assert seen["agent"] == "audit-test"
        assert seen["ip"]  # the test client's address


# --------------------------------------------------------------------------- #
# Redaction of sensitive data
# --------------------------------------------------------------------------- #


class TestRedaction:
    async def test_credentials_in_inputs_are_redacted(self, rec):
        entry = await rec.service.record(
            AuditLogType.USER_LOGIN,
            "auth.login",
            inputs={
                "email": "a@b.io",
                "password": "hunter2",
                "access_token": JWT,
                "refresh_token": "r-1",
                "api_key": API_KEY,
                "Authorization": f"Bearer {JWT}",
                "nested": {"client_secret": "s3cret", "keep": "visible"},
            },
        )

        assert entry.inputs["email"] == "a@b.io"
        for key in ("password", "access_token", "refresh_token", "api_key", "Authorization"):
            assert entry.inputs[key] == REDACTED, key
        assert entry.inputs["nested"] == {"client_secret": REDACTED, "keep": "visible"}
        dumped = _dump(entry)
        for secret in ("hunter2", JWT, API_KEY, "s3cret"):
            assert secret not in dumped

    async def test_credentials_in_outputs_and_steps_are_redacted(self, rec):
        entry = await rec.service.record(
            AuditLogType.USER_LOGIN,
            "auth.login",
            processing_steps=[{"step": "issue", "password": "hunter2"}],
            outputs={"token": JWT, "user": "u"},
        )

        assert entry.processing_steps[0]["password"] == REDACTED
        assert entry.outputs == {"token": REDACTED, "user": "u"}

    async def test_secrets_inside_free_text_are_redacted(self, rec):
        entry = await rec.service.record(
            AuditLogType.ASSISTANT_RESPONSE,
            f"reply with {API_KEY}",
            description=f"called with Bearer {JWT} and password=hunter2",
            inputs={"question": f"my key is {API_KEY}"},
        )

        assert API_KEY not in _dump(entry)
        assert JWT not in _dump(entry)
        assert "hunter2" not in _dump(entry)
        assert REDACTED in entry.description

    async def test_token_counters_are_not_mistaken_for_credentials(self, rec):
        entry = await rec.service.record(
            AuditLogType.QUESTION_GENERATED,
            "q",
            token_usage={"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            inputs={"max_tokens": 256},
        )

        assert entry.token_usage == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        assert entry.inputs == {"max_tokens": 256}

    async def test_bytes_are_never_stored(self, rec):
        entry = await rec.service.record(
            AuditLogType.DOCUMENT_UPLOADED, "upload", inputs={"content": b"%PDF-secret-bytes"}
        )

        assert entry.inputs == {"content": "<17 bytes>"}

    async def test_large_values_are_truncated(self, rec):
        entry = await rec.service.record(
            AuditLogType.USER_ACTION, "a", inputs={"text": "x" * 10_000, "items": list(range(500))}
        )

        assert len(entry.inputs["text"]) < 2200
        assert "truncated" in entry.inputs["text"]
        assert len(entry.inputs["items"]) == 51  # 50 items and a "more items" note


# --------------------------------------------------------------------------- #
# Audit failures are swallowed
# --------------------------------------------------------------------------- #


class TestAuditFailuresAreSwallowed:
    async def test_commit_failure_returns_none_and_rolls_back(self):
        rec = Recorder(fail_on_commit=True)

        result = await rec.service.record(AuditLogType.USER_ACTION, "a")

        assert result is None
        assert rec.entries == []
        (session,) = rec.sessions
        assert session.rolled_back and session.closed

    async def test_session_factory_failure_returns_none(self):
        async def broken() -> AsyncSession:
            raise ConnectionError("no database")

        service = AuditService(broken)

        assert await service.record(AuditLogType.USER_ACTION, "a") is None

    async def test_invalid_event_type_returns_none(self, rec):
        assert await rec.service.record("not-an-event", "a") is None  # type: ignore[arg-type]
        assert rec.entries == []

    async def test_invalid_status_returns_none(self, rec):
        assert await rec.service.record(AuditLogType.USER_ACTION, "a", status="maybe") is None

    async def test_decorated_function_result_is_unchanged_when_audit_fails(self):
        rec = Recorder(fail_on_commit=True)

        @audit_log(AuditLogType.QUIZ_CREATED, service=rec.service)
        async def create(user_id: str) -> dict:
            return {"quiz": 1}

        assert await create(user_id="u") == {"quiz": 1}

    async def test_decorated_function_exception_is_unchanged_when_audit_fails(self):
        rec = Recorder(fail_on_commit=True)
        original = ValueError("boom")

        @audit_log(AuditLogType.QUIZ_CREATED, service=rec.service)
        async def create() -> None:
            raise original

        with pytest.raises(ValueError) as caught:
            await create()
        assert caught.value is original

    async def test_unserializable_collaborators_do_not_break_the_call(self, rec):
        class Weird:
            def __getattribute__(self, name):  # any inspection raises
                raise RuntimeError("no peeking")

        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def act(thing: object) -> str:
            return "ok"

        assert await act(Weird()) == "ok"


# --------------------------------------------------------------------------- #
# AI decision tracking
# --------------------------------------------------------------------------- #


class TestAIDecisionTracking:
    async def test_decorator_records_inputs_outputs_and_duration(self, rec):
        uid = uuid.uuid4()

        @audit_log(
            AuditLogType.QUIZ_CREATED,
            "quiz.generate",
            component="quiz_generator",
            service=rec.service,
        )
        async def generate(user_id: uuid.UUID, topic: str, count: int = 3) -> dict:
            return {"questions": count, "topic": topic}

        result = await generate(uid, "Calvin Cycle", count=5)

        assert result == {"questions": 5, "topic": "Calvin Cycle"}
        entry = rec.last
        assert entry.event_type is AuditLogType.QUIZ_CREATED
        assert entry.event_name == "quiz.generate"
        assert entry.component == "quiz_generator"
        assert entry.user_id == uid
        assert entry.status == "success"
        assert entry.inputs == {"user_id": str(uid), "topic": "Calvin Cycle", "count": 5}
        assert entry.outputs == {"questions": 5, "topic": "Calvin Cycle"}
        assert entry.execution_time_ms is not None and entry.execution_time_ms.isdigit()
        assert entry.error_type is None

    async def test_ai_event_types_default_to_the_configured_model(self, rec):
        @audit_log(AuditLogType.ANSWER_EVALUATED, service=rec.service)
        async def evaluate() -> dict:
            return {"score": 1.0}

        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def act() -> dict:
            return {}

        await evaluate()
        await act()

        assert rec.entries[0].ai_model_used == settings.LLM_MODEL
        assert rec.entries[1].ai_model_used is None

    def test_every_ai_component_event_is_an_ai_event_type(self):
        assert {
            AuditLogType.QUESTION_GENERATED,
            AuditLogType.ANSWER_EVALUATED,
            AuditLogType.GAP_ANALYZED,
            AuditLogType.PLAN_GENERATED,
            AuditLogType.QUIZ_CREATED,
            AuditLogType.ASSISTANT_RESPONSE,
            AuditLogType.TOPIC_MAPPED,
        } == AI_EVENT_TYPES
        assert AuditLogType.USER_ACTION not in AI_EVENT_TYPES

    async def test_explicit_model_overrides_default(self, rec):
        @audit_log(AuditLogType.GAP_ANALYZED, model="custom-model", service=rec.service)
        async def analyze() -> dict:
            return {}

        await analyze()

        assert rec.last.ai_model_used == "custom-model"

    async def test_steps_and_annotations_are_recorded(self, rec):
        @audit_log(AuditLogType.ASSISTANT_RESPONSE, service=rec.service)
        async def answer(question: str) -> dict:
            audit_step("retrieve", chunks=4)
            audit_step("generate", password="hunter2")
            audit_annotate(
                ai_model_used="gemini-2",
                confidence_scores={"grounding": 0.91},
                token_usage={"prompt_tokens": 100, "completion_tokens": 20},
                resource_type="chat_message",
                resource_id="3b241101-e2bb-4255-8caa-cf4b9dbd5ba4",
                description="Answered with 4 sources",
            )
            return {"answer": "42"}

        await answer("what?")

        entry = rec.last
        assert [s["step"] for s in entry.processing_steps] == ["retrieve", "generate"]
        assert entry.processing_steps[0]["chunks"] == 4
        assert "at" in entry.processing_steps[0]
        assert entry.processing_steps[1]["password"] == REDACTED
        assert entry.ai_model_used == "gemini-2"
        assert entry.confidence_scores == {"grounding": 0.91}
        assert entry.token_usage == {"prompt_tokens": 100, "completion_tokens": 20}
        assert entry.resource_type == "chat_message"
        assert entry.resource_id == uuid.UUID("3b241101-e2bb-4255-8caa-cf4b9dbd5ba4")
        assert entry.description == "Answered with 4 sources"

    async def test_confidence_function_maps_result_to_scores(self, rec):
        @audit_log(
            AuditLogType.ANSWER_EVALUATED,
            confidence=lambda result: {"score": result["confidence"]},
            service=rec.service,
        )
        async def evaluate() -> dict:
            return {"confidence": 0.77}

        await evaluate()

        assert rec.last.confidence_scores == {"score": 0.77}

    async def test_annotated_scores_take_precedence_over_confidence_function(self, rec):
        @audit_log(
            AuditLogType.ANSWER_EVALUATED,
            confidence=lambda result: {"score": 0.1},
            service=rec.service,
        )
        async def evaluate() -> dict:
            audit_annotate(confidence_scores={"score": 0.9})
            return {}

        await evaluate()

        assert rec.last.confidence_scores == {"score": 0.9}

    async def test_user_defaults_to_current_user_id(self, rec):
        uid = uuid.uuid4()

        @audit_log(AuditLogType.PLAN_GENERATED, service=rec.service)
        async def generate(current_user: SimpleNamespace) -> dict:
            return {}

        await generate(SimpleNamespace(id=uid, password_hash="x"))

        assert rec.last.user_id == uid

    async def test_user_and_resource_from_result(self, rec):
        quiz_id = uuid.uuid4()

        @audit_log(
            AuditLogType.QUIZ_CREATED,
            user_id=lambda args, result: result["owner"],
            resource_type="quiz",
            resource_id=lambda args, result: result["id"],
            service=rec.service,
        )
        async def create() -> dict:
            return {"owner": uuid.UUID(int=7), "id": quiz_id}

        await create()

        assert rec.last.user_id == uuid.UUID(int=7)
        assert rec.last.resource_type == "quiz"
        assert rec.last.resource_id == quiz_id

    async def test_resource_id_from_argument_path(self, rec):
        quiz_id = uuid.uuid4()

        @audit_log(
            AuditLogType.QUIZ_COMPLETED, resource_type="quiz", resource_id="request.quiz_id",
            service=rec.service,
        )
        async def complete(request: SimpleNamespace) -> None:
            return None

        await complete(SimpleNamespace(quiz_id=quiz_id))

        assert rec.last.resource_id == quiz_id

    async def test_include_exclude_and_non_data_arguments(self, rec):
        @audit_log(AuditLogType.USER_ACTION, exclude=["secret_note"], service=rec.service)
        async def act(session: AsyncSession, keep: str, secret_note: str) -> None:
            return None

        await act(AsyncSession(), "k", "n")

        assert rec.last.inputs == {"keep": "k"}

        @audit_log(AuditLogType.USER_ACTION, include=["only"], service=rec.service)
        async def act2(only: str, other: str) -> None:
            return None

        await act2("o", "x")

        assert rec.last.inputs == {"only": "o"}

    async def test_capture_output_false_and_output_mapper(self, rec):
        @audit_log(AuditLogType.USER_ACTION, capture_output=False, service=rec.service)
        async def hidden() -> dict:
            return {"private": "data"}

        @audit_log(
            AuditLogType.USER_ACTION, output=lambda r: {"count": len(r)}, service=rec.service
        )
        async def listing() -> list:
            return [1, 2, 3]

        await hidden()
        await listing()

        assert rec.entries[0].outputs is None
        assert rec.entries[1].outputs == {"count": 3}

    async def test_non_mapping_result_is_wrapped(self, rec):
        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def number() -> int:
            return 5

        await number()

        assert rec.last.outputs == {"result": 5}

    async def test_component_defaults_to_class_name(self, rec):
        class QuizGenerator:
            @audit_log(AuditLogType.QUIZ_CREATED, service=rec.service)
            async def generate(self, topic: str) -> str:
                return topic

        await QuizGenerator().generate("t")

        assert rec.last.component == "QuizGenerator"
        assert rec.last.event_name == "generate"
        assert rec.last.inputs == {"topic": "t"}  # ``self`` is not recorded

    async def test_secrets_in_arguments_and_results_are_redacted(self, rec):
        @audit_log(AuditLogType.USER_LOGIN, service=rec.service)
        async def login(email: str, password: str) -> dict:
            return {"access_token": JWT, "token_type": "bearer"}

        await login("a@b.io", "hunter2")

        entry = rec.last
        assert entry.inputs == {"email": "a@b.io", "password": REDACTED}
        assert entry.outputs["access_token"] == REDACTED
        assert "hunter2" not in _dump(entry) and JWT not in _dump(entry)

    async def test_disabled_service_skips_auditing_but_runs_function(self):
        rec = Recorder(enabled=False)

        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def act() -> str:
            return "done"

        assert await act() == "done"
        assert rec.entries == [] and rec.sessions == []

    async def test_audit_step_and_annotate_outside_audited_call_do_nothing(self):
        audit_step("lonely", detail=1)
        audit_annotate(ai_model_used="m")  # no error, no effect

    async def test_annotate_rejects_unknown_fields(self, rec):
        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def act() -> None:
            audit_annotate(status="success")

        # the ValueError is raised by the audited function, so it is audited as a failure
        with pytest.raises(ValueError):
            await act()
        assert rec.last.status == "failure"

    def test_decorator_rejects_sync_functions(self):
        with pytest.raises(TypeError):

            @audit_log(AuditLogType.USER_ACTION)
            def sync_function() -> None:  # type: ignore[misc]
                return None

    async def test_wrapper_keeps_function_metadata(self, rec):
        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def documented(a: int) -> int:
            """Docstring."""
            return a

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Docstring."


# --------------------------------------------------------------------------- #
# Failures are recorded while the exception propagates
# --------------------------------------------------------------------------- #


class ServiceError(Exception):
    def __init__(self, user_message: str) -> None:
        super().__init__(f"internal: {user_message}")
        self.user_message = user_message


class TestFailureRecording:
    async def test_failure_is_recorded_and_exception_propagates_unchanged(self, rec):
        original = RuntimeError("LLM unavailable")

        @audit_log(AuditLogType.QUESTION_GENERATED, service=rec.service)
        async def generate(topic: str) -> None:
            audit_step("prompt")
            raise original

        with pytest.raises(RuntimeError) as caught:
            await generate("Photosynthesis")

        assert caught.value is original
        entry = rec.last
        assert entry.status == "failure"
        assert entry.error_type == "RuntimeError"
        assert entry.inputs == {"topic": "Photosynthesis"}
        assert entry.outputs == {"error": "RuntimeError"}
        assert [s["step"] for s in entry.processing_steps] == ["prompt"]
        assert entry.execution_time_ms is not None

    async def test_exception_message_is_not_stored(self, rec):
        @audit_log(AuditLogType.USER_LOGIN, service=rec.service)
        async def login() -> None:
            raise ValueError(f"bad credentials for a@b.io password=hunter2 {API_KEY}")

        with pytest.raises(ValueError):
            await login()

        dumped = _dump(rec.last)
        assert "a@b.io" not in dumped and "hunter2" not in dumped and API_KEY not in dumped

    async def test_client_facing_messages_are_stored(self, rec):
        @audit_log(AuditLogType.QUIZ_CREATED, service=rec.service)
        async def create() -> None:
            raise ServiceError("Not enough material to create a quiz")

        @audit_log(AuditLogType.RESOURCE_ACCESS, service=rec.service)
        async def read() -> None:
            raise HTTPException(status_code=403, detail="Forbidden")

        for call in (create, read):
            with pytest.raises(Exception):
                await call()

        assert rec.entries[0].outputs == {
            "error": "ServiceError",
            "message": "Not enough material to create a quiz",
        }
        assert rec.entries[1].outputs == {
            "error": "HTTPException",
            "status_code": 403,
            "message": "Forbidden",
        }

    async def test_user_is_known_even_when_call_fails(self, rec):
        uid = uuid.uuid4()

        @audit_log(AuditLogType.PLAN_GENERATED, service=rec.service)
        async def generate(user_id: uuid.UUID) -> None:
            raise RuntimeError

        with pytest.raises(RuntimeError):
            await generate(uid)

        assert rec.last.user_id == uid
        assert rec.last.status == "failure"

    async def test_annotations_made_before_the_failure_are_kept(self, rec):
        @audit_log(AuditLogType.ASSISTANT_RESPONSE, service=rec.service)
        async def answer() -> None:
            audit_annotate(token_usage={"prompt_tokens": 9})
            raise RuntimeError

        with pytest.raises(RuntimeError):
            await answer()

        assert rec.last.token_usage == {"prompt_tokens": 9}

    async def test_each_failed_call_is_one_entry_and_success_afterwards_is_clean(self, rec):
        calls = {"n": 0}

        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def flaky() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                audit_step("first-try-step")
                raise RuntimeError
            return "ok"

        with pytest.raises(RuntimeError):
            await flaky()
        assert await flaky() == "ok"

        assert [e.status for e in rec.entries] == ["failure", "success"]
        assert rec.entries[1].processing_steps is None  # no leakage between calls

    async def test_cancellation_is_not_audited_as_failure(self, rec):
        import asyncio

        @audit_log(AuditLogType.USER_ACTION, service=rec.service)
        async def cancelled() -> None:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await cancelled()

        assert rec.entries == []


# --------------------------------------------------------------------------- #
# Default service
# --------------------------------------------------------------------------- #


class TestDefaultService:
    def teardown_method(self):
        set_audit_service(None)

    async def test_decorator_uses_the_process_wide_service(self, rec):
        set_audit_service(rec.service)

        @audit_log(AuditLogType.USER_ACTION)
        async def act() -> None:
            return None

        await act()

        assert len(rec.entries) == 1

    def test_set_audit_service_replaces_and_restores(self, rec):
        set_audit_service(rec.service)
        assert get_audit_service() is rec.service

        set_audit_service(None)
        default = get_audit_service()
        assert default is not rec.service
        assert default.enabled == settings.AUDIT_LOGGING_ENABLED
