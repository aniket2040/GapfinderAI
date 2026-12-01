"""Answer evaluation hand-off (Req 4.1).

Answer submission (``backend.services.answer_service``) stores the answer,
commits, and then calls an ``AnswerEvaluationTrigger`` with the new answer's
id. The trigger decides how evaluation runs: inline, in a background task or
on a queue.

``get_evaluation_trigger`` picks the trigger from ``settings.EVALUATION_MODE``:

* ``"inline"`` (default): ``InlineEvaluationTrigger`` from
  ``backend.ai.answer_evaluator_service`` evaluates the answer in the same
  request, on the request's session, and commits the result. The answer is
  then ``completed`` (or ``failed`` when the models are unavailable). An
  evaluated answer cannot be resubmitted (``AnswerAlreadyEvaluatedError``);
  a failed one can.
* ``"pending"``: ``PendingEvaluationTrigger`` does nothing, so submitted
  answers keep ``metadata["evaluation_status"] == "pending"`` until an
  evaluator processes them (for example ``AnswerEvaluator.evaluate_attempt``
  or the Celery queue of task 23).

A trigger must not raise for a missing or already evaluated answer, but
callers still treat any exception as non-fatal: the answer is saved and stays
pending.
"""

from __future__ import annotations

import uuid
from typing import Protocol, runtime_checkable

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.database.base import get_db_session

logger = get_logger(__name__)

# Key in ``Answer.metadata_`` holding the evaluation status.
META_EVALUATION_STATUS = "evaluation_status"
EVALUATION_PENDING = "pending"
EVALUATION_COMPLETED = "completed"
EVALUATION_FAILED = "failed"

EVALUATION_MODE_INLINE = "inline"
EVALUATION_MODE_PENDING = "pending"


@runtime_checkable
class AnswerEvaluationTrigger(Protocol):
    """Starts evaluation of a stored, committed answer."""

    async def trigger(self, answer_id: uuid.UUID) -> None:
        ...


class PendingEvaluationTrigger:
    """Trigger that runs nothing; the answer keeps its "pending" status."""

    async def trigger(self, answer_id: uuid.UUID) -> None:
        logger.debug(
            "Answer evaluation not configured; answer left pending",
            extra={"answer_id": str(answer_id)},
        )


_default_trigger = PendingEvaluationTrigger()


async def get_evaluation_trigger(
    session: AsyncSession = Depends(get_db_session),
) -> AnswerEvaluationTrigger:
    """FastAPI dependency: the trigger used after an answer is submitted.

    ``session`` is the request's session (FastAPI caches the dependency per
    request, so it is the one the answer service uses).
    """
    if settings.EVALUATION_MODE != EVALUATION_MODE_INLINE:
        return _default_trigger
    # Imported here: the evaluator imports this module (status constants)
    from backend.ai.answer_evaluator_service import (
        InlineEvaluationTrigger,
        build_answer_evaluator,
    )

    return InlineEvaluationTrigger(
        lambda: build_answer_evaluator(
            session, max_attempts=settings.EVALUATION_INLINE_MAX_ATTEMPTS
        )
    )
