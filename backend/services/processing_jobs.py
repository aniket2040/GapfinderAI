"""Dispatching of background document-processing jobs.

The upload endpoint only needs to hand a stored document over to the
processing pipeline and get back a job id. ``IProcessingJobDispatcher`` is
that seam. The default ``BackgroundProcessingJobDispatcher`` runs the
pipeline (``document_processing.run_document_processing``) as an asyncio
task in the API process. ``InMemoryProcessingJobDispatcher`` only records
jobs and is used in tests. The Celery-backed dispatcher (task 23) will
replace the default through ``get_processing_job_dispatcher``.

Requirement: 1.2 (uploaded material is processed asynchronously).
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from backend.core.logging import get_logger

logger = get_logger(__name__)


class ProcessingDispatchError(Exception):
    """The job could not be handed to the processing backend."""


@dataclass(frozen=True)
class ProcessingJob:
    """A processing job queued for one uploaded document."""

    job_id: str
    document_id: uuid.UUID
    user_id: uuid.UUID
    enqueued_at: datetime


class IProcessingJobDispatcher(ABC):
    """Queues a document for asynchronous processing."""

    @abstractmethod
    async def dispatch(
        self, *, document_id: uuid.UUID, user_id: uuid.UUID
    ) -> ProcessingJob:
        """Queue processing for ``document_id`` and return the job.

        Raises:
            ProcessingDispatchError: if the job could not be queued.
        """


class InMemoryProcessingJobDispatcher(IProcessingJobDispatcher):
    """Records jobs in memory without executing them.

    Placeholder until the Celery dispatcher exists. Jobs are lost on restart.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, ProcessingJob] = {}

    async def dispatch(
        self, *, document_id: uuid.UUID, user_id: uuid.UUID
    ) -> ProcessingJob:
        job = ProcessingJob(
            job_id=str(uuid.uuid4()),
            document_id=document_id,
            user_id=user_id,
            enqueued_at=datetime.now(timezone.utc),
        )
        self._jobs[job.job_id] = job
        logger.info("Queued processing job %s for document %s", job.job_id, document_id)
        return job

    def get(self, job_id: str) -> Optional[ProcessingJob]:
        return self._jobs.get(job_id)

    @property
    def jobs(self) -> list[ProcessingJob]:
        return list(self._jobs.values())


JobRunner = Callable[[uuid.UUID], Awaitable[Any]]


async def _default_runner(document_id: uuid.UUID) -> Any:
    from backend.services.document_processing import run_document_processing

    return await run_document_processing(document_id)


class BackgroundProcessingJobDispatcher(IProcessingJobDispatcher):
    """Runs the processing pipeline as an asyncio task in this process.

    The upload request returns as soon as the task is scheduled. Jobs are
    lost if the process stops before they finish; the Celery dispatcher
    (task 23) removes that limitation.
    """

    def __init__(self, runner: Optional[JobRunner] = None) -> None:
        self._runner: JobRunner = runner or _default_runner
        # Strong references so running tasks are not garbage collected.
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    async def dispatch(
        self, *, document_id: uuid.UUID, user_id: uuid.UUID
    ) -> ProcessingJob:
        job = ProcessingJob(
            job_id=str(uuid.uuid4()),
            document_id=document_id,
            user_id=user_id,
            enqueued_at=datetime.now(timezone.utc),
        )
        try:
            task = asyncio.get_running_loop().create_task(
                self._run(job), name=f"process-document-{document_id}"
            )
        except RuntimeError as exc:
            raise ProcessingDispatchError("No running event loop") from exc
        self._tasks[job.job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job.job_id, None))
        logger.info("Started processing job %s for document %s", job.job_id, document_id)
        return job

    async def _run(self, job: ProcessingJob) -> None:
        try:
            await self._runner(job.document_id)
        except Exception:
            logger.exception("Processing job %s failed", job.job_id)

    @property
    def pending(self) -> list[asyncio.Task[Any]]:
        return list(self._tasks.values())

    async def wait_all(self) -> None:
        """Wait for all running jobs (used at shutdown and in tests)."""
        while self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)


_dispatcher: Optional[IProcessingJobDispatcher] = None


def get_processing_job_dispatcher() -> IProcessingJobDispatcher:
    """Process-wide dispatcher (usable as a FastAPI dependency)."""
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = BackgroundProcessingJobDispatcher()
    return _dispatcher
