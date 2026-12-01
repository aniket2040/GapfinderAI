"""Chat model factory.

``get_chat_model`` builds the LangChain chat model named by ``LLM_PROVIDER``
and ``LLM_MODEL``, or returns ``None`` when no model can be built (missing
API key, provider without an installed client). Callers treat ``None`` as
"generation not available" (for example ``QuizGenerator`` reports
``MSG_GENERATION_UNAVAILABLE``) instead of failing at import time.

Supported providers:

* ``openai``: ``langchain_openai.ChatOpenAI`` with ``OPENAI_API_KEY``.
* ``gemini``: ``langchain_google_genai.ChatGoogleGenerativeAI`` with
  ``GEMINI_API_KEY``, if that package is installed.

The model is wrapped in ``ResilientChatModel``: ``ainvoke`` retries transient
failures and stops calling a failing provider through a circuit breaker
(backend/core/resilience.py). It also records call count, duration and token
usage as Prometheus metrics (backend/core/metrics.py).

API keys come from settings (environment / ``.env``) only and are never
logged.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from backend.ai.rag_engine import ChatModel
from backend.core.logging import get_logger
from backend.core.metrics import record_llm_call
from backend.core.resilience import CircuitOpenError, resilient_call

logger = get_logger(__name__)


def _build_openai(settings: Any) -> Optional[ChatModel]:
    api_key = getattr(settings, "OPENAI_API_KEY", None)
    if not api_key:
        logger.warning("LLM_PROVIDER is 'openai' but OPENAI_API_KEY is not set")
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning("langchain-openai is not installed; no chat model available")
        return None
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        openai_api_key=api_key,
    )


def _build_gemini(settings: Any) -> Optional[ChatModel]:
    api_key = getattr(settings, "GEMINI_API_KEY", None)
    if not api_key:
        logger.warning("LLM_PROVIDER is 'gemini' but GEMINI_API_KEY is not set")
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        logger.warning(
            "langchain-google-genai is not installed; no chat model available"
        )
        return None
    return ChatGoogleGenerativeAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        google_api_key=api_key,
        # langchain-google-genai 1.0.1 rejects a leading SystemMessage otherwise.
        convert_system_message_to_human=True,
    )


_BUILDERS = {"openai": _build_openai, "gemini": _build_gemini}

LLM_BREAKER_NAME = "llm"


class ResilientChatModel:
    """Chat model whose ``ainvoke`` retries transient failures behind a circuit breaker.

    Retries (``LLM_RETRY_MAX_ATTEMPTS``) and the breaker (``CIRCUIT_BREAKER_*``)
    come from backend/core/resilience.py. While the breaker is open ``ainvoke``
    raises ``CircuitOpenError`` at once; callers that already handle chat model
    failures treat it like any other provider error. Other attributes are
    delegated to the wrapped model.
    """

    def __init__(self, inner: ChatModel, *, cfg: Any = None, name: str = LLM_BREAKER_NAME) -> None:
        self._inner = inner
        self._cfg = cfg
        self._name = name

    @property
    def wrapped(self) -> ChatModel:
        return self._inner

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
        from backend.core.config import settings as app_settings

        cfg = self._cfg or app_settings
        started = time.perf_counter()
        try:
            response = await resilient_call(
                self._name,
                lambda: self._inner.ainvoke(input, **kwargs),
                max_attempts=cfg.LLM_RETRY_MAX_ATTEMPTS,
                cfg=cfg,
            )
        except Exception as exc:
            outcome = "circuit_open" if isinstance(exc, CircuitOpenError) else "error"
            record_llm_call(self._inner, outcome, time.perf_counter() - started)
            raise
        # Request count, duration and token usage (backend/core/metrics.py).
        record_llm_call(self._inner, "success", time.perf_counter() - started, response)
        return response

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("__") or attr in ("_inner", "_cfg", "_name"):
            raise AttributeError(attr)
        return getattr(self._inner, attr)


def get_chat_model(settings: Any = None) -> Optional[ChatModel]:
    """Chat model from settings, or ``None`` if it cannot be built."""
    if settings is None:
        from backend.core.config import settings as app_settings

        settings = app_settings
    provider = (getattr(settings, "LLM_PROVIDER", "") or "").strip().lower()
    builder = _BUILDERS.get(provider)
    if builder is None:
        logger.warning("Unknown LLM_PROVIDER %r; no chat model available", provider)
        return None
    try:
        model = builder(settings)
        # Resilience settings always come from the application settings.
        return ResilientChatModel(model) if model is not None else None
    except Exception:
        # Misconfiguration must not surface as a 500 with internal details.
        logger.exception("Could not create the %s chat model", provider)
        return None
