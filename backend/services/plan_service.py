"""Wiring of the revision plan service for the API (task 18.1).

``get_plan_generator`` is the FastAPI dependency that builds a
request-scoped ``RevisionPlanGenerator`` on the request's database session.
It gets a ``GapAnalyzer`` (``build_gap_analyzer``) so plan updates can
re-run the gap analysis on new quiz results (``update_plan(reanalyze=True)``).
Tests replace it with ``app.dependency_overrides``.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.plan_generator import RevisionPlanGenerator
from backend.database.base import get_db_session
from backend.services.gap_service import build_gap_analyzer


def build_plan_generator(session: AsyncSession, **kwargs: Any) -> RevisionPlanGenerator:
    """A ``RevisionPlanGenerator`` on ``session`` with a gap analyzer.

    ``kwargs`` go to ``RevisionPlanGenerator``.
    """
    kwargs.setdefault("gap_analyzer", build_gap_analyzer(session))
    return RevisionPlanGenerator(session, **kwargs)


async def get_plan_generator(
    session: AsyncSession = Depends(get_db_session),
) -> RevisionPlanGenerator:
    """FastAPI dependency: a ``RevisionPlanGenerator`` on the request's session."""
    return build_plan_generator(session)


__all__ = ["build_plan_generator", "get_plan_generator"]
