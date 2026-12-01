"""Wiring of the quiz generation service for the API.

``get_quiz_generator`` is the FastAPI dependency used by
``POST /api/quizzes/generate``. It builds a request-scoped ``RAGEngine`` and
``QuizGenerator`` on the request's database session. Tests replace it with
``app.dependency_overrides[get_quiz_generator]``.

The re-ranker and chat model are built once per process (the cross-encoder
loads its weights on first use, so a new instance per request would reload
them). The embedding model is cheap and built per request.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.quiz_generator import QuizGenerator
from backend.ai.rag_engine import ChatModel, RAGEngine
from backend.ai.retrieval.reranker import IReranker, get_reranker
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.infrastructure.embeddings import EmbeddingError, get_embedding_model
from backend.infrastructure.llm import get_chat_model
from backend.infrastructure.vector_store import VectorStoreError, get_vector_store

logger = get_logger(__name__)

MSG_QUIZ_SERVICE_UNAVAILABLE = (
    "Quiz generation is not available right now. Please try again later."
)


@lru_cache(maxsize=1)
def _shared_reranker() -> Optional[IReranker]:
    return get_reranker(settings)


@lru_cache(maxsize=1)
def _shared_chat_model() -> Optional[ChatModel]:
    return get_chat_model(settings)


def build_quiz_generator(session: AsyncSession) -> QuizGenerator:
    """A ``QuizGenerator`` on ``session`` with the app's models.

    Raises:
        EmbeddingError, VectorStoreError: the embedding model or vector
            store is misconfigured. A missing chat model is not an error
            here; the service then reports that generation is unavailable.
    """
    embedding_model = get_embedding_model(settings)
    vector_store = get_vector_store(session)
    llm = _shared_chat_model()
    rag_engine = RAGEngine(
        embedding_model,
        vector_store,
        session=session,
        reranker=_shared_reranker(),
        rerank_candidate_multiplier=settings.RERANK_CANDIDATE_MULTIPLIER,
        max_context_tokens=settings.RAG_MAX_CONTEXT_TOKENS,
        llm=llm,
    )
    return QuizGenerator(session, rag_engine, llm=llm)


async def get_quiz_generator(
    session: AsyncSession = Depends(get_db_session),
) -> QuizGenerator:
    """FastAPI dependency: a ``QuizGenerator`` on the request's session.

    Raises:
        HTTPException(503): if the embedding model or vector store is
            misconfigured. A missing chat model is not an error here; the
            service then reports that generation is unavailable.
    """
    try:
        return build_quiz_generator(session)
    except (EmbeddingError, VectorStoreError):
        logger.exception("Quiz generation dependencies are misconfigured")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "QUIZ_GENERATION_UNAVAILABLE",
                "message": MSG_QUIZ_SERVICE_UNAVAILABLE,
            },
        ) from None
