"""Embedding models for retrieval (RAG).

Chunks and queries are turned into fixed-size vectors before they are
stored in, or searched against, the vector store. ``IEmbeddingModel`` is the
seam; the implementations are:

* ``GeminiEmbeddingModel``: Gemini API (``gemini-embedding-001`` by default),
  called over REST with ``batchEmbedContents``.
* ``OpenAIEmbeddingModel``: OpenAI embeddings API (``text-embedding-ada-002``
  or ``text-embedding-3-*``).
* ``SentenceTransformerEmbeddingModel``: a local sentence-transformers model
  (``all-MiniLM-L6-v2``). Needs no API key.

``get_embedding_model`` picks one from settings (``EMBEDDING_PROVIDER``,
falling back to ``LLM_PROVIDER``). Every model returns vectors of exactly
``EMBEDDING_DIMENSION`` floats, because the vector store column has a fixed
size; a model that cannot produce that size is rejected at construction or
on the first call.

API models split input into batches of ``EMBEDDING_BATCH_SIZE`` texts and
retry rate-limit, server and network errors with exponential backoff. All
failures surface as ``EmbeddingError`` subclasses.

Requirements: 3.1 (questions are generated from retrieved chunks),
7.1 (assistant answers are grounded in retrieved content).
"""

from __future__ import annotations

import asyncio
import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Optional, Sequence, TypeVar

import httpx

logger = logging.getLogger(__name__)

Vector = list[float]
T = TypeVar("T")
SleepFn = Callable[[float], Awaitable[None]]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class EmbeddingError(Exception):
    """Base class for embedding failures."""


class EmbeddingConfigurationError(EmbeddingError):
    """The model is misconfigured (missing key, unknown provider, bad size)."""


class EmbeddingAPIError(EmbeddingError):
    """The embedding backend failed or returned an unusable response.

    ``retryable`` is True for rate limits, server errors and network
    problems. When raised to the caller, retries have already been used up.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


def _is_retryable_status(status_code: int) -> bool:
    return status_code in (408, 429) or status_code >= 500


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IEmbeddingModel(ABC):
    """Turns text into vectors of ``dimension`` floats."""

    provider: str = ""
    model_name: str = ""
    dimension: int = 0

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed texts for storage (e.g. content chunks).

        Returns one vector per text, in input order. Returns an empty list
        for empty input.

        Raises:
            ValueError: if any text is empty or whitespace-only.
            EmbeddingAPIError: if the backend fails after retries.
        """

    @abstractmethod
    async def embed_query(self, text: str) -> Vector:
        """Embed a search query.

        Raises:
            ValueError: if ``text`` is empty or whitespace-only.
            EmbeddingAPIError: if the backend fails after retries.
        """


def _validate_texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, str):
        raise TypeError("embed_documents expects a sequence of strings")
    items = list(texts)
    for i, text in enumerate(items):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"text at index {i} is empty")
    return items


def _batches(items: list[T], size: int) -> list[list[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _l2_normalize(vector: Sequence[float]) -> Vector:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return [float(v) for v in vector]
    return [float(v) / norm for v in vector]


class _BatchingEmbeddingModel(IEmbeddingModel):
    """Shared batching, retry and response checks for remote APIs.

    Subclasses implement ``_embed_batch`` for a single API call.
    """

    def __init__(
        self,
        *,
        model_name: str,
        dimension: int,
        batch_size: int,
        max_retries: int,
        retry_base_delay: float,
        sleep: Optional[SleepFn],
    ) -> None:
        if dimension <= 0:
            raise EmbeddingConfigurationError("dimension must be positive")
        if batch_size <= 0:
            raise EmbeddingConfigurationError("batch_size must be positive")
        if max_retries < 0:
            raise EmbeddingConfigurationError("max_retries must not be negative")
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._sleep: SleepFn = sleep or asyncio.sleep

    @abstractmethod
    async def _embed_batch(self, texts: list[str], *, is_query: bool) -> list[Vector]:
        """Embed one batch with a single API call. Raise EmbeddingAPIError."""

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        items = _validate_texts(texts)
        vectors: list[Vector] = []
        for batch in _batches(items, self.batch_size):
            vectors.extend(await self._embed_with_retry(batch, is_query=False))
        return vectors

    async def embed_query(self, text: str) -> Vector:
        (item,) = _validate_texts([text])
        (vector,) = await self._embed_with_retry([item], is_query=True)
        return vector

    async def _embed_with_retry(
        self, texts: list[str], *, is_query: bool
    ) -> list[Vector]:
        attempt = 0
        while True:
            try:
                vectors = await self._embed_batch(texts, is_query=is_query)
                return self._check_vectors(vectors, expected=len(texts))
            except EmbeddingAPIError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    logger.error(
                        "Embedding request failed",
                        extra={
                            "provider": self.provider,
                            "model": self.model_name,
                            "status_code": exc.status_code,
                            "attempts": attempt + 1,
                            "batch_size": len(texts),
                        },
                    )
                    raise
                delay = self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Embedding request failed; retrying",
                    extra={
                        "provider": self.provider,
                        "model": self.model_name,
                        "status_code": exc.status_code,
                        "attempt": attempt + 1,
                        "delay_seconds": delay,
                    },
                )
                attempt += 1
                await self._sleep(delay)

    def _check_vectors(self, vectors: list[Vector], *, expected: int) -> list[Vector]:
        if len(vectors) != expected:
            raise EmbeddingAPIError(
                f"expected {expected} embeddings, got {len(vectors)}",
                provider=self.provider,
            )
        for vector in vectors:
            if len(vector) != self.dimension:
                raise EmbeddingAPIError(
                    f"expected embedding dimension {self.dimension}, "
                    f"got {len(vector)}",
                    provider=self.provider,
                )
        return vectors


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# gemini-embedding-001 accepts any size up to 3072; 768, 1536 and 3072 are
# the recommended ones.
GEMINI_MAX_DIMENSION = 3072
GEMINI_MAX_BATCH_SIZE = 100  # batchEmbedContents limit


class GeminiEmbeddingModel(_BatchingEmbeddingModel):
    """Gemini embeddings via the ``batchEmbedContents`` REST endpoint.

    Documents use task type ``RETRIEVAL_DOCUMENT`` and queries
    ``RETRIEVAL_QUERY``. Vectors are requested at ``dimension`` and
    L2-normalized, since Gemini only normalizes the full 3072-size output.
    """

    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        *,
        batch_size: int = GEMINI_MAX_BATCH_SIZE,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        timeout: float = 30.0,
        base_url: str = GEMINI_API_BASE_URL,
        http_client: Optional[httpx.AsyncClient] = None,
        sleep: Optional[SleepFn] = None,
    ) -> None:
        if not api_key:
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY is required for Gemini embeddings"
            )
        if dimension > GEMINI_MAX_DIMENSION:
            raise EmbeddingConfigurationError(
                f"Gemini embeddings support at most {GEMINI_MAX_DIMENSION} "
                f"dimensions, got {dimension}"
            )
        super().__init__(
            model_name=model_name.removeprefix("models/"),
            dimension=dimension,
            batch_size=min(batch_size, GEMINI_MAX_BATCH_SIZE),
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            sleep=sleep,
        )
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/models/{self.model_name}:batchEmbedContents"
        self._timeout = timeout
        self._client = http_client

    async def _embed_batch(self, texts: list[str], *, is_query: bool) -> list[Vector]:
        task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        body = {
            "requests": [
                {
                    "model": f"models/{self.model_name}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": self.dimension,
                }
                for text in texts
            ]
        }
        headers = {"x-goog-api-key": self._api_key}
        try:
            if self._client is not None:
                response = await self._client.post(
                    self._url, json=body, headers=headers, timeout=self._timeout
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(self._url, json=body, headers=headers)
        except httpx.HTTPError as exc:  # timeouts, connection errors
            raise EmbeddingAPIError(
                f"Gemini embedding request failed: {exc!r}",
                provider=self.provider,
                retryable=True,
            ) from exc

        if response.status_code != 200:
            raise EmbeddingAPIError(
                f"Gemini embedding request returned {response.status_code}: "
                f"{_error_message(response)}",
                provider=self.provider,
                status_code=response.status_code,
                retryable=_is_retryable_status(response.status_code),
            )
        try:
            embeddings = response.json()["embeddings"]
            return [_l2_normalize(item["values"]) for item in embeddings]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingAPIError(
                "Gemini embedding response was malformed",
                provider=self.provider,
                status_code=response.status_code,
            ) from exc


def _error_message(response: httpx.Response) -> str:
    """Pull the API's error message without echoing request content."""
    try:
        return str(response.json()["error"]["message"])[:500]
    except Exception:
        return response.reason_phrase or "unknown error"


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #

# Fixed output sizes; text-embedding-3-* can be shortened with `dimensions`.
OPENAI_FIXED_DIMENSIONS = {"text-embedding-ada-002": 1536}
OPENAI_MAX_DIMENSIONS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}
OPENAI_MAX_BATCH_SIZE = 2048


class OpenAIEmbeddingModel(_BatchingEmbeddingModel):
    """OpenAI embeddings through the official ``openai`` async client."""

    provider = "openai"

    def __init__(
        self,
        api_key: Optional[str],
        model_name: str = "text-embedding-3-small",
        dimension: int = 1536,
        *,
        batch_size: int = 100,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        timeout: float = 30.0,
        client: Any = None,
        sleep: Optional[SleepFn] = None,
    ) -> None:
        fixed = OPENAI_FIXED_DIMENSIONS.get(model_name)
        if fixed is not None and dimension != fixed:
            raise EmbeddingConfigurationError(
                f"{model_name} produces {fixed}-dimension vectors; "
                f"EMBEDDING_DIMENSION is {dimension}"
            )
        maximum = OPENAI_MAX_DIMENSIONS.get(model_name)
        if maximum is not None and dimension > maximum:
            raise EmbeddingConfigurationError(
                f"{model_name} supports at most {maximum} dimensions, got {dimension}"
            )
        super().__init__(
            model_name=model_name,
            dimension=dimension,
            batch_size=min(batch_size, OPENAI_MAX_BATCH_SIZE),
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            sleep=sleep,
        )
        # ada-002 rejects the `dimensions` parameter.
        self._send_dimensions = fixed is None
        if client is None:
            if not api_key:
                raise EmbeddingConfigurationError(
                    "OPENAI_API_KEY is required for OpenAI embeddings"
                )
            from openai import AsyncOpenAI

            # Retries are handled here so all providers behave the same.
            client = AsyncOpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self._client = client

    async def _embed_batch(self, texts: list[str], *, is_query: bool) -> list[Vector]:
        import openai

        kwargs: dict[str, Any] = {"model": self.model_name, "input": texts}
        if self._send_dimensions:
            kwargs["dimensions"] = self.dimension
        try:
            response = await self._client.embeddings.create(**kwargs)
        except openai.APIStatusError as exc:
            raise EmbeddingAPIError(
                f"OpenAI embedding request returned {exc.status_code}: {exc.message}",
                provider=self.provider,
                status_code=exc.status_code,
                retryable=_is_retryable_status(exc.status_code),
            ) from exc
        except openai.APIConnectionError as exc:  # includes timeouts
            raise EmbeddingAPIError(
                f"OpenAI embedding request failed: {exc!r}",
                provider=self.provider,
                retryable=True,
            ) from exc
        except openai.OpenAIError as exc:
            raise EmbeddingAPIError(
                f"OpenAI embedding request failed: {exc!r}", provider=self.provider
            ) from exc
        data = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in data]


# --------------------------------------------------------------------------- #
# Local sentence-transformers
# --------------------------------------------------------------------------- #


class SentenceTransformerEmbeddingModel(IEmbeddingModel):
    """A local sentence-transformers model (``all-MiniLM-L6-v2`` by default).

    The model is loaded on first use, and encoding runs in a worker thread
    so it does not block the event loop. Vectors are L2-normalized.
    """

    provider = "sentence_transformers"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimension: int = 384,
        *,
        batch_size: int = 32,
        device: Optional[str] = None,
        model: Any = None,
    ) -> None:
        if dimension <= 0:
            raise EmbeddingConfigurationError("dimension must be positive")
        if batch_size <= 0:
            raise EmbeddingConfigurationError("batch_size must be positive")
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self._device = device
        self._model = model
        self._load_lock = asyncio.Lock()
        if model is not None:
            self._check_model_dimension(model)

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        items = _validate_texts(texts)
        if not items:
            return []
        model = await self._get_model()
        return await asyncio.to_thread(self._encode, model, items)

    async def embed_query(self, text: str) -> Vector:
        (item,) = _validate_texts([text])
        model = await self._get_model()
        (vector,) = await asyncio.to_thread(self._encode, model, [item])
        return vector

    async def _get_model(self) -> Any:
        if self._model is None:
            async with self._load_lock:
                if self._model is None:
                    model = await asyncio.to_thread(self._load_model)
                    self._check_model_dimension(model)
                    self._model = model
        return self._model

    def _load_model(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer(self.model_name, device=self._device)
        except Exception as exc:  # ImportError, download or load failures
            raise EmbeddingAPIError(
                f"could not load sentence-transformers model {self.model_name!r}: {exc!r}",
                provider=self.provider,
            ) from exc

    def _check_model_dimension(self, model: Any) -> None:
        actual = model.get_sentence_embedding_dimension()
        if actual is not None and actual != self.dimension:
            raise EmbeddingConfigurationError(
                f"{self.model_name} produces {actual}-dimension vectors; "
                f"EMBEDDING_DIMENSION is {self.dimension}"
            )

    def _encode(self, model: Any, texts: list[str]) -> list[Vector]:
        try:
            array = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingAPIError(
                f"sentence-transformers encoding failed: {exc!r}",
                provider=self.provider,
            ) from exc
        vectors = [[float(v) for v in row] for row in array]
        if len(vectors) != len(texts) or any(len(v) != self.dimension for v in vectors):
            raise EmbeddingAPIError(
                "sentence-transformers returned vectors of the wrong shape",
                provider=self.provider,
            )
        return vectors


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

_LOCAL_PROVIDERS = {"local", "sentence_transformers", "sentence-transformers"}


def get_embedding_model(settings: Any = None) -> IEmbeddingModel:
    """Build the embedding model named by settings.

    The provider is ``EMBEDDING_PROVIDER`` if set, otherwise ``LLM_PROVIDER``.
    ``EMBEDDING_MODEL`` and ``EMBEDDING_DIMENSION`` apply to every provider.

    Raises:
        EmbeddingConfigurationError: for an unknown provider, a missing API
            key, or a dimension the model cannot produce.
    """
    if settings is None:
        from backend.core.config import settings as app_settings

        settings = app_settings

    provider = (
        getattr(settings, "EMBEDDING_PROVIDER", None) or settings.LLM_PROVIDER or ""
    ).strip().lower()
    model_name = settings.EMBEDDING_MODEL
    dimension = settings.EMBEDDING_DIMENSION
    batch_size = getattr(settings, "EMBEDDING_BATCH_SIZE", 100)
    max_retries = getattr(settings, "EMBEDDING_MAX_RETRIES", 3)
    timeout = getattr(settings, "EMBEDDING_TIMEOUT_SECONDS", 30.0)

    model: IEmbeddingModel
    if provider == "gemini":
        model = GeminiEmbeddingModel(
            api_key=settings.GEMINI_API_KEY or "",
            model_name=model_name,
            dimension=dimension,
            batch_size=batch_size,
            max_retries=max_retries,
            timeout=timeout,
        )
    elif provider == "openai":
        model = OpenAIEmbeddingModel(
            api_key=settings.OPENAI_API_KEY,
            model_name=model_name,
            dimension=dimension,
            batch_size=batch_size,
            max_retries=max_retries,
            timeout=timeout,
        )
    elif provider in _LOCAL_PROVIDERS:
        model = SentenceTransformerEmbeddingModel(
            model_name=model_name, dimension=dimension, batch_size=batch_size
        )
    else:
        raise EmbeddingConfigurationError(f"unknown embedding provider {provider!r}")

    # Redis cache of vectors; only when the settings define the cache options.
    from backend.infrastructure.embedding_cache import maybe_cache_embeddings

    return maybe_cache_embeddings(model, settings)
