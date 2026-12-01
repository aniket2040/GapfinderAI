"""Audit trail of AI decisions, user actions and resource access.

Every entry is one ``AuditLog`` row with the inputs, processing steps and
outputs of the audited operation (Req 11.6). Three ways to write entries:

* ``@audit_log(...)`` wraps an async function (an AI component method or a
  route handler). It records the call arguments as inputs, the result as
  outputs, the duration, and the outcome (``success`` or ``failure`` with the
  exception class name). The exception is re-raised unchanged.
* ``AuditService.record`` / ``record_user_action`` / ``record_resource_access``
  write an entry directly.
* Inside an audited function, ``audit_step`` adds a processing step and
  ``audit_annotate`` sets the model, confidence scores, token usage, user or
  resource of the entry. Both do nothing outside an audited call.

Guarantees:

* Auditing never changes the result of the audited operation. Failures while
  collecting or writing an entry are logged and swallowed.
* By default an entry is written with its own session and committed at once,
  so it survives a rollback of the request's transaction (failed operations
  are audited too). Pass ``session=`` to ``record`` to write inside a
  caller's transaction instead.
* Values pass through ``backend.core.redaction``: passwords, tokens, API keys
  and other credentials are replaced with ``[REDACTED]``, bytes are never
  stored, and large values are cut. Exception messages are not stored.
* The client IP and user agent come from ``AuditContextMiddleware``
  (``backend.core.audit_context``).

``AUDIT_LOGGING_ENABLED=false`` turns the default service into a no-op.

Requirements: 11.1, 11.2, 11.3, 11.4, 11.5, 11.6.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import time
import typing
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

from fastapi import BackgroundTasks, Request, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.audit_context import current_client_info
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.core.redaction import scrub_text, to_jsonable
from backend.models.audit import AuditLog, AuditLogType, AuditStatus

logger = get_logger(__name__)

IdLike = Union[uuid.UUID, str]
SessionFactory = Callable[[], Awaitable[AsyncSession]]
# A name (or dotted path) of an argument, or a function of (arguments, result).
ValueSpec = Union[str, Callable[[Mapping[str, Any], Any], Any]]

# Event types written by AI components.
AI_EVENT_TYPES = frozenset(
    {
        AuditLogType.QUESTION_GENERATED,
        AuditLogType.ANSWER_EVALUATED,
        AuditLogType.GAP_ANALYZED,
        AuditLogType.PLAN_GENERATED,
        AuditLogType.QUIZ_CREATED,
        AuditLogType.ASSISTANT_RESPONSE,
        AuditLogType.TOPIC_MAPPED,
    }
)

MAX_QUERY_LIMIT = 1000
MAX_STEPS = 100
_ANNOTATABLE = frozenset(
    {
        "user_id",
        "resource_type",
        "resource_id",
        "ai_model_used",
        "confidence_scores",
        "token_usage",
        "description",
    }
)


def _as_uuid(value: Any) -> Optional[uuid.UUID]:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        return None


def _cut(value: Optional[str], length: int) -> Optional[str]:
    if value is None:
        return None
    return str(value)[:length]


def _as_json_object(value: Any) -> Optional[dict[str, Any]]:
    """Redacted JSON object for a JSONB object column (non-objects are wrapped)."""
    if value is None:
        return None
    safe = to_jsonable(value)
    return safe if isinstance(safe, dict) else {"value": safe}


class AuditService:
    """Writes and reads ``audit_logs`` rows.

    ``session_factory`` returns a new ``AsyncSession`` (default:
    ``DatabaseManager.get_session``). A disabled service ignores all writes.
    """

    def __init__(
        self, session_factory: Optional[SessionFactory] = None, *, enabled: bool = True
    ) -> None:
        self._session_factory = session_factory
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def _new_session(self) -> AsyncSession:
        if self._session_factory is not None:
            return await self._session_factory()
        from backend.database.base import DatabaseManager

        return await DatabaseManager.get_session()

    def _build(
        self,
        event_type: AuditLogType,
        event_name: str,
        *,
        user_id: Optional[IdLike],
        description: Optional[str],
        component: Optional[str],
        status: Union[AuditStatus, str],
        error_type: Optional[str],
        inputs: Any,
        processing_steps: Optional[Sequence[Mapping[str, Any]]],
        outputs: Any,
        ai_model_used: Optional[str],
        confidence_scores: Any,
        resource_type: Optional[str],
        resource_id: Optional[IdLike],
        execution_time_ms: Optional[int],
        token_usage: Any,
        user_ip: Optional[str],
        user_agent: Optional[str],
    ) -> AuditLog:
        client = current_client_info()
        steps = None
        if processing_steps:
            steps = [to_jsonable(dict(s)) for s in list(processing_steps)[:MAX_STEPS]]
        return AuditLog(
            id=uuid.uuid4(),
            user_id=_as_uuid(user_id),
            event_type=AuditLogType(event_type),
            event_name=_cut(scrub_text(event_name, max_length=255), 255),
            description=scrub_text(description) if description else None,
            component=_cut(component, 100),
            status=AuditStatus(status).value,
            error_type=_cut(error_type, 100),
            inputs=_as_json_object(inputs),
            processing_steps=steps,
            outputs=_as_json_object(outputs),
            ai_model_used=_cut(ai_model_used, 100),
            confidence_scores=_as_json_object(confidence_scores),
            resource_type=_cut(resource_type, 100),
            resource_id=_as_uuid(resource_id),
            execution_time_ms=None if execution_time_ms is None else str(int(execution_time_ms))[:10],
            token_usage=_as_json_object(token_usage),
            user_ip=_cut(user_ip or client.ip, 45),
            user_agent=_cut(user_agent or client.user_agent, 500),
        )

    async def record(
        self,
        event_type: AuditLogType,
        event_name: str,
        *,
        user_id: Optional[IdLike] = None,
        description: Optional[str] = None,
        component: Optional[str] = None,
        status: Union[AuditStatus, str] = AuditStatus.SUCCESS,
        error_type: Optional[str] = None,
        inputs: Any = None,
        processing_steps: Optional[Sequence[Mapping[str, Any]]] = None,
        outputs: Any = None,
        ai_model_used: Optional[str] = None,
        confidence_scores: Any = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[IdLike] = None,
        execution_time_ms: Optional[int] = None,
        token_usage: Any = None,
        user_ip: Optional[str] = None,
        user_agent: Optional[str] = None,
        session: Optional[AsyncSession] = None,
    ) -> Optional[AuditLog]:
        """Write one entry; returns it, or None when disabled or when writing failed.

        Without ``session`` the entry is committed in its own session. With
        ``session`` it is added in a savepoint of the caller's transaction,
        which the caller commits.
        """
        if not self._enabled:
            return None
        try:
            entry = self._build(
                event_type,
                event_name,
                user_id=user_id,
                description=description,
                component=component,
                status=status,
                error_type=error_type,
                inputs=inputs,
                processing_steps=processing_steps,
                outputs=outputs,
                ai_model_used=ai_model_used,
                confidence_scores=confidence_scores,
                resource_type=resource_type,
                resource_id=resource_id,
                execution_time_ms=execution_time_ms,
                token_usage=token_usage,
                user_ip=user_ip,
                user_agent=user_agent,
            )
            if session is not None:
                async with session.begin_nested():
                    session.add(entry)
            else:
                owned = await self._new_session()
                try:
                    owned.add(entry)
                    await owned.commit()
                except Exception:
                    await owned.rollback()
                    raise
                finally:
                    await owned.close()
        except Exception:
            logger.exception(
                "Audit entry could not be written",
                extra={"audit_event_type": str(getattr(event_type, "value", event_type))},
            )
            return None
        logger.info(
            "Audit event",
            extra={
                "audit_event_type": entry.event_type.value,
                "audit_event_name": entry.event_name,
                "audit_status": entry.status,
                "audit_component": entry.component,
                "audit_id": str(entry.id),
            },
        )
        return entry

    async def record_user_action(
        self, action: str, *, user_id: Optional[IdLike] = None, **fields: Any
    ) -> Optional[AuditLog]:
        """Entry for something a user did (``USER_ACTION``)."""
        return await self.record(
            AuditLogType.USER_ACTION, action, user_id=user_id, **fields
        )

    async def record_resource_access(
        self,
        resource_type: str,
        resource_id: Optional[IdLike] = None,
        *,
        user_id: Optional[IdLike] = None,
        access: str = "read",
        **fields: Any,
    ) -> Optional[AuditLog]:
        """Entry for a user reading or changing a resource (``RESOURCE_ACCESS``)."""
        return await self.record(
            AuditLogType.RESOURCE_ACCESS,
            f"{resource_type}.{access}",
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            **fields,
        )


async def query_audit_logs(
    session: AsyncSession,
    *,
    user_id: Optional[IdLike] = None,
    event_type: Optional[AuditLogType] = None,
    component: Optional[str] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[IdLike] = None,
    status: Optional[Union[AuditStatus, str]] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    limit: int = 100,
    offset: int = 0,
) -> list[AuditLog]:
    """Audit entries matching all given filters, newest first.

    ``since`` is inclusive and ``until`` exclusive. ``limit`` is capped at
    ``MAX_QUERY_LIMIT``. An unparsable ``user_id`` or ``resource_id`` matches
    nothing.
    """
    stmt = select(AuditLog)
    for column, raw in (("user_id", user_id), ("resource_id", resource_id)):
        if raw is not None:
            parsed = _as_uuid(raw)
            if parsed is None:
                return []
            stmt = stmt.where(getattr(AuditLog, column) == parsed)
    if event_type is not None:
        stmt = stmt.where(AuditLog.event_type == AuditLogType(event_type))
    if component is not None:
        stmt = stmt.where(AuditLog.component == component)
    if resource_type is not None:
        stmt = stmt.where(AuditLog.resource_type == resource_type)
    if status is not None:
        stmt = stmt.where(AuditLog.status == AuditStatus(status).value)
    if since is not None:
        stmt = stmt.where(AuditLog.created_at >= since)
    if until is not None:
        stmt = stmt.where(AuditLog.created_at < until)
    stmt = (
        stmt.order_by(AuditLog.created_at.desc(), AuditLog.id)
        .limit(max(1, min(int(limit), MAX_QUERY_LIMIT)))
        .offset(max(0, int(offset)))
    )
    return list((await session.scalars(stmt)).all())


# --------------------------------------------------------------------------- #
# Default service
# --------------------------------------------------------------------------- #

_service: Optional[AuditService] = None


def get_audit_service() -> AuditService:
    """The process-wide service used by ``audit_log`` (also a FastAPI dependency)."""
    global _service
    if _service is None:
        _service = AuditService(enabled=settings.AUDIT_LOGGING_ENABLED)
    return _service


def set_audit_service(service: Optional[AuditService]) -> None:
    """Replace the process-wide service; ``None`` restores the default."""
    global _service
    _service = service


# --------------------------------------------------------------------------- #
# Context of the audited call
# --------------------------------------------------------------------------- #


@dataclass
class _CallContext:
    steps: list[dict[str, Any]] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)


_current_call: ContextVar[Optional[_CallContext]] = ContextVar("audit_call", default=None)


def audit_step(name: str, **details: Any) -> None:
    """Add a processing step to the entry of the running audited call."""
    call = _current_call.get()
    if call is not None and len(call.steps) < MAX_STEPS:
        call.steps.append({"step": name, "at": datetime.now().astimezone().isoformat(), **details})


def audit_annotate(**fields: Any) -> None:
    """Set entry fields of the running audited call.

    Allowed: ``user_id``, ``resource_type``, ``resource_id``, ``ai_model_used``,
    ``confidence_scores``, ``token_usage``, ``description``. Values given here
    take precedence over the ones the decorator derives.
    """
    unknown = set(fields) - _ANNOTATABLE
    if unknown:
        raise ValueError(f"Cannot annotate {sorted(unknown)}; allowed: {sorted(_ANNOTATABLE)}")
    call = _current_call.get()
    if call is not None:
        call.fields.update(fields)


# --------------------------------------------------------------------------- #
# Decorator
# --------------------------------------------------------------------------- #

_SKIPPED_ARGUMENTS = frozenset({"self", "cls"})
_NON_DATA_TYPES = (AsyncSession, Request, Response, BackgroundTasks)


def _bind(signature: inspect.Signature, args: tuple, kwargs: dict) -> dict[str, Any]:
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return {}  # the call itself is invalid; the function raises its own error
    return dict(bound.arguments)


def _lookup(path: str, arguments: Mapping[str, Any]) -> Any:
    """Value of argument ``a`` or attribute path ``a.b.c`` of an argument."""
    head, *rest = path.split(".")
    value = arguments.get(head)
    for attr in rest:
        if value is None:
            return None
        value = getattr(value, attr, None)
    return value


def _resolve(spec: Optional[ValueSpec], arguments: Mapping[str, Any], result: Any = None) -> Any:
    if spec is None:
        return None
    if callable(spec):
        return spec(arguments, result)
    return _lookup(spec, arguments)


def _default_user_id(arguments: Mapping[str, Any]) -> Any:
    for path in ("user_id", "current_user.id", "user.id"):
        value = _lookup(path, arguments)
        if value is not None:
            return value
    return None


def _collect_inputs(
    arguments: Mapping[str, Any], include: Optional[Sequence[str]], exclude: Sequence[str]
) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    for name, value in arguments.items():
        if name in _SKIPPED_ARGUMENTS or name in exclude:
            continue
        if include is not None and name not in include:
            continue
        if isinstance(value, _NON_DATA_TYPES):
            continue
        if isinstance(value, UploadFile):  # never the file content
            value = {"filename": value.filename, "content_type": value.content_type}
        safe = to_jsonable(value)
        # Services and other dependencies serialize to "<TypeName>"; they are not inputs.
        if isinstance(safe, str) and safe == f"<{type(value).__name__}>":
            continue
        inputs[name] = safe
    return inputs


def _failure_outputs(exc: BaseException) -> dict[str, Any]:
    outputs: dict[str, Any] = {"error": type(exc).__name__}
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        outputs["status_code"] = code
    # ``user_message`` (service errors) and ``detail`` (HTTPException) are written
    # for clients; other exception messages may contain user data.
    for attr in ("user_message", "detail"):
        message = getattr(exc, attr, None)
        if isinstance(message, str):
            outputs["message"] = message
            break
    return outputs


def _safely(fn: Callable[[], Any], what: str, default: Any = None) -> Any:
    try:
        return fn()
    except Exception:
        logger.warning("Audit could not determine %s", what, exc_info=True)
        return default


def audit_log(
    event_type: AuditLogType,
    event_name: Optional[str] = None,
    *,
    component: Optional[str] = None,
    user_id: Optional[ValueSpec] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[ValueSpec] = None,
    include: Optional[Sequence[str]] = None,
    exclude: Sequence[str] = (),
    capture_output: bool = True,
    output: Optional[Callable[[Any], Any]] = None,
    confidence: Optional[Callable[[Any], Optional[Mapping[str, Any]]]] = None,
    model: Optional[str] = None,
    description: Optional[str] = None,
    service: Optional[AuditService] = None,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Audit every call of an async function.

    Args:
        event_type: Kind of event. AI event types default ``ai_model_used`` to
            ``settings.LLM_MODEL``.
        event_name: Defaults to the function name.
        component: Defaults to the name of the class (instance methods) or module.
        user_id: Argument name or dotted path (``"current_user.id"``), or a
            function of ``(arguments, result)``. Default: the ``user_id``
            argument, else ``current_user.id`` or ``user.id``. The id is read
            before the call, because a failed call can expire ORM objects.
        resource_type / resource_id: Affected resource; ``resource_id`` as
            ``user_id``.
        include / exclude: Argument names to record (default all) and to omit.
            Sessions, requests and dependencies are never recorded, uploaded
            files only by name and type.
        capture_output / output: Record the result (default) or not;
            ``output`` maps the result to what is recorded.
        confidence: Maps the result to the entry's confidence scores.
        model: Value of ``ai_model_used``.
        description: Free text for the entry.
        service: Use this service instead of the process-wide one.

    The decorated function behaves as before: it returns the same value and
    raises the same exceptions. Put ``@audit_log`` above ``@require_permission``
    so that denied requests are audited too.
    """

    def decorator(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        if not inspect.iscoroutinefunction(func):
            raise TypeError("audit_log can only decorate async functions")
        signature = inspect.signature(func)
        name = event_name or func.__name__
        qualname_parts = func.__qualname__.split(".")
        default_component = (
            qualname_parts[-2] if len(qualname_parts) > 1 and qualname_parts[-2] != "<locals>"
            else func.__module__.rsplit(".", 1)[-1]
        )
        entry_model = model if model is not None else (
            settings.LLM_MODEL if event_type in AI_EVENT_TYPES else None
        )

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            svc = service or get_audit_service()
            if not svc.enabled:
                return await func(*args, **kwargs)

            arguments = _bind(signature, args, kwargs)
            inputs = _safely(lambda: _collect_inputs(arguments, include, exclude), "inputs", {})
            pre_user = _safely(
                lambda: _resolve(user_id, arguments) if user_id and not callable(user_id)
                else (None if user_id else _default_user_id(arguments)),
                "user",
            )
            pre_resource = _safely(
                lambda: _resolve(resource_id, arguments)
                if resource_id and not callable(resource_id) else None,
                "resource",
            )
            call = _CallContext()
            token = _current_call.set(call)
            started = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                elapsed = int((time.perf_counter() - started) * 1000)
                await _emit(svc, call, AuditStatus.FAILURE, elapsed, None, exc,
                            pre_user, pre_resource, arguments, inputs)
                raise
            finally:
                _current_call.reset(token)
            elapsed = int((time.perf_counter() - started) * 1000)
            await _emit(svc, call, AuditStatus.SUCCESS, elapsed, result, None,
                        pre_user, pre_resource, arguments, inputs)
            return result

        _resolve_string_annotations(func, wrapper, signature)

        async def _emit(
            svc: AuditService,
            call: _CallContext,
            status: AuditStatus,
            elapsed_ms: int,
            result: Any,
            exc: Optional[BaseException],
            pre_user: Any,
            pre_resource: Any,
            arguments: Mapping[str, Any],
            inputs: Mapping[str, Any],
        ) -> None:
            failed = exc is not None
            try:
                fields = dict(call.fields)
                user = fields.pop("user_id", None) or pre_user
                resource = fields.pop("resource_id", None) or pre_resource
                # Functions of the result only run for successful calls
                if user is None and callable(user_id) and not failed:
                    user = _safely(lambda: user_id(arguments, result), "user")
                if resource is None and callable(resource_id) and not failed:
                    resource = _safely(lambda: resource_id(arguments, result), "resource")

                if failed:
                    outputs: Any = _failure_outputs(exc)
                elif not capture_output:
                    outputs = None
                else:
                    shown = _safely(lambda: output(result) if output else result, "output")
                    outputs = shown if isinstance(shown, Mapping) else {"result": shown}

                scores = fields.pop("confidence_scores", None)
                if scores is None and confidence is not None and not failed:
                    scores = _safely(lambda: confidence(result), "confidence")

                await svc.record(
                    event_type,
                    name,
                    user_id=user,
                    description=fields.pop("description", None) or description,
                    component=component or default_component,
                    status=status,
                    error_type=type(exc).__name__ if failed else None,
                    inputs=inputs,
                    processing_steps=call.steps,
                    outputs=outputs,
                    ai_model_used=fields.pop("ai_model_used", None) or entry_model,
                    confidence_scores=scores,
                    resource_type=fields.pop("resource_type", None) or resource_type,
                    resource_id=resource,
                    execution_time_ms=elapsed_ms,
                    token_usage=fields.pop("token_usage", None),
                    user_ip=_request_ip(arguments),
                    user_agent=_request_agent(arguments),
                )
            except Exception:
                logger.exception("Audit entry could not be prepared")

        return wrapper

    return decorator


def _resolve_string_annotations(
    func: Callable[..., Any], wrapper: Callable[..., Any], signature: inspect.Signature
) -> None:
    """Give ``wrapper`` a signature with annotations resolved in ``func``'s module.

    FastAPI resolves string annotations (``from __future__ import annotations``)
    against the globals of the callable it is given, which is this module for
    the wrapper. Resolving them here keeps decorated route handlers working.
    """
    try:
        hints = typing.get_type_hints(func, include_extras=True)
    except Exception:
        return  # leave the signature as it is
    params = [
        p.replace(annotation=hints.get(p.name, p.annotation))
        for p in signature.parameters.values()
    ]
    wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=params, return_annotation=hints.get("return", signature.return_annotation)
    )


def _request_of(arguments: Mapping[str, Any]) -> Optional[Request]:
    for value in arguments.values():
        if isinstance(value, Request):
            return value
    return None


def _request_ip(arguments: Mapping[str, Any]) -> Optional[str]:
    request = _request_of(arguments)
    if request is None or request.client is None:
        return None
    return request.client.host


def _request_agent(arguments: Mapping[str, Any]) -> Optional[str]:
    request = _request_of(arguments)
    return request.headers.get("user-agent") if request is not None else None
