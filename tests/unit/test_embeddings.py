"""Unit tests for backend.infrastructure.embeddings.

External calls are replaced with httpx.MockTransport (Gemini), a fake
``embeddings.create`` client (OpenAI) and a fake model (sentence-transformers).
No network access is needed.
"""

import json
import math
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pytest

from backend.core.config import Settings
from backend.infrastructure.embeddings import (
    EmbeddingAPIError,
    EmbeddingConfigurationError,
    GeminiEmbeddingModel,
    IEmbeddingModel,
    OpenAIEmbeddingModel,
    SentenceTransformerEmbeddingModel,
    get_embedding_model,
)

DIM = 8


async def no_sleep(_delay: float) -> None:
    return None


def vector_for(text: str, dim: int = DIM) -> list[float]:
    """Deterministic, text-dependent, non-normalized vector."""
    return [float(len(text) + i + 1) for i in range(dim)]


def is_unit(vector: list[float]) -> bool:
    return math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-6)


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #


class GeminiServer:
    """Fake batchEmbedContents endpoint. ``failures`` are returned first."""

    def __init__(self, failures=(), dim: int = DIM):
        self.failures = list(failures)
        self.dim = dim
        self.requests: list[dict] = []
        self.headers: list[httpx.Headers] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(request.headers)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure, json={"error": {"message": "boom"}})
        embeddings = [
            {"values": vector_for(r["content"]["parts"][0]["text"], self.dim)}
            for r in body["requests"]
        ]
        return httpx.Response(200, json={"embeddings": embeddings})

    def model(self, **kwargs) -> GeminiEmbeddingModel:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        kwargs.setdefault("dimension", DIM)
        return GeminiEmbeddingModel(
            api_key="test-key", http_client=client, sleep=no_sleep, **kwargs
        )


async def test_gemini_embeds_documents_in_batches_preserving_order():
    server = GeminiServer()
    model = server.model(batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    vectors = await model.embed_documents(texts)

    assert isinstance(model, IEmbeddingModel)
    assert [len(r["requests"]) for r in server.requests] == [2, 2, 1]
    assert len(vectors) == len(texts)
    for text, vector in zip(texts, vectors):
        assert len(vector) == DIM
        assert is_unit(vector)
        expected = vector_for(text)
        norm = math.sqrt(sum(v * v for v in expected))
        assert vector == pytest.approx([v / norm for v in expected])


async def test_gemini_request_shape_and_api_key_header():
    server = GeminiServer()
    model = server.model(model_name="models/gemini-embedding-001")

    await model.embed_documents(["chunk"])
    await model.embed_query("question")

    doc, query = (r["requests"][0] for r in server.requests)
    assert doc["model"] == "models/gemini-embedding-001"
    assert doc["taskType"] == "RETRIEVAL_DOCUMENT"
    assert doc["outputDimensionality"] == DIM
    assert query["taskType"] == "RETRIEVAL_QUERY"
    assert all(h["x-goog-api-key"] == "test-key" for h in server.headers)


async def test_gemini_batch_size_capped_at_api_limit():
    server = GeminiServer()
    model = server.model(batch_size=500)
    await model.embed_documents([f"t{i}" for i in range(150)])
    assert [len(r["requests"]) for r in server.requests] == [100, 50]


async def test_empty_input_makes_no_request():
    server = GeminiServer()
    assert await server.model().embed_documents([]) == []
    assert server.requests == []


@pytest.mark.parametrize("texts", [["ok", ""], ["   "]])
async def test_blank_text_is_rejected(texts):
    with pytest.raises(ValueError):
        await GeminiServer().model().embed_documents(texts)


async def test_blank_query_is_rejected():
    with pytest.raises(ValueError):
        await GeminiServer().model().embed_query("  ")


@pytest.mark.parametrize(
    "failure", [429, 500, 503, httpx.ConnectTimeout("timed out")]
)
async def test_gemini_retries_transient_failures(failure):
    server = GeminiServer(failures=[failure, failure])
    vector = await server.model(max_retries=3).embed_query("hello")
    assert len(vector) == DIM
    assert len(server.requests) == 3


async def test_gemini_retry_uses_exponential_backoff():
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    server = GeminiServer(failures=[500, 500, 500])
    client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    model = GeminiEmbeddingModel(
        api_key="k", dimension=DIM, http_client=client, sleep=record,
        max_retries=3, retry_base_delay=0.5,
    )
    await model.embed_query("hello")
    assert delays == [0.5, 1.0, 2.0]


async def test_gemini_gives_up_after_max_retries():
    server = GeminiServer(failures=[503] * 10)
    with pytest.raises(EmbeddingAPIError) as info:
        await server.model(max_retries=2).embed_query("hello")
    assert info.value.status_code == 503
    assert info.value.retryable
    assert info.value.provider == "gemini"
    assert len(server.requests) == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_gemini_client_errors_are_not_retried(status):
    server = GeminiServer(failures=[status])
    with pytest.raises(EmbeddingAPIError) as info:
        await server.model(max_retries=3).embed_query("hello")
    assert info.value.status_code == status
    assert not info.value.retryable
    assert "boom" in str(info.value)
    assert len(server.requests) == 1


async def test_gemini_wrong_dimension_is_an_error():
    server = GeminiServer(dim=DIM + 1)
    with pytest.raises(EmbeddingAPIError, match="dimension"):
        await server.model().embed_query("hello")


async def test_gemini_malformed_response_is_an_error():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"x": 1}))
    )
    model = GeminiEmbeddingModel(api_key="k", dimension=DIM, http_client=client)
    with pytest.raises(EmbeddingAPIError, match="malformed"):
        await model.embed_query("hello")


def test_gemini_requires_api_key_and_valid_dimension():
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
        GeminiEmbeddingModel(api_key="")
    with pytest.raises(EmbeddingConfigurationError):
        GeminiEmbeddingModel(api_key="k", dimension=4096)


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #


class FakeOpenAIEmbeddings:
    def __init__(self, failures=(), dim: int = DIM):
        self.failures = list(failures)
        self.dim = dim
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.failures:
            raise self.failures.pop(0)
        # Return items out of order to check that `index` is respected.
        data = [
            SimpleNamespace(index=i, embedding=vector_for(t, self.dim))
            for i, t in enumerate(kwargs["input"])
        ]
        return SimpleNamespace(data=list(reversed(data)))


def openai_model(fake: FakeOpenAIEmbeddings, **kwargs) -> OpenAIEmbeddingModel:
    kwargs.setdefault("dimension", DIM)
    return OpenAIEmbeddingModel(
        api_key=None, client=SimpleNamespace(embeddings=fake), sleep=no_sleep, **kwargs
    )


def status_error(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    response = httpx.Response(status, request=request)
    return openai.APIStatusError("failed", response=response, body=None)


async def test_openai_batches_and_orders_by_index():
    fake = FakeOpenAIEmbeddings()
    model = openai_model(fake, batch_size=2)
    texts = ["a", "bb", "ccc"]

    vectors = await model.embed_documents(texts)

    assert [len(c["input"]) for c in fake.calls] == [2, 1]
    assert fake.calls[0]["dimensions"] == DIM
    assert vectors == [vector_for(t) for t in texts]


async def test_openai_retries_rate_limit_then_fails_on_bad_request():
    fake = FakeOpenAIEmbeddings(failures=[status_error(429)])
    assert len(await openai_model(fake).embed_query("q")) == DIM
    assert len(fake.calls) == 2

    fake = FakeOpenAIEmbeddings(failures=[status_error(400)])
    with pytest.raises(EmbeddingAPIError) as info:
        await openai_model(fake).embed_query("q")
    assert info.value.status_code == 400
    assert len(fake.calls) == 1


async def test_openai_connection_errors_are_retried():
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    fake = FakeOpenAIEmbeddings(failures=[openai.APIConnectionError(request=request)])
    await openai_model(fake).embed_query("q")
    assert len(fake.calls) == 2


def test_openai_ada_requires_its_fixed_dimension():
    with pytest.raises(EmbeddingConfigurationError, match="1536"):
        OpenAIEmbeddingModel(api_key="k", model_name="text-embedding-ada-002", dimension=768)


async def test_openai_ada_does_not_send_dimensions():
    fake = FakeOpenAIEmbeddings(dim=1536)
    model = openai_model(fake, model_name="text-embedding-ada-002", dimension=1536)
    await model.embed_query("q")
    assert "dimensions" not in fake.calls[0]


def test_openai_requires_api_key():
    with pytest.raises(EmbeddingConfigurationError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingModel(api_key=None, dimension=DIM)


# --------------------------------------------------------------------------- #
# Sentence-transformers
# --------------------------------------------------------------------------- #


class FakeSentenceTransformer:
    def __init__(self, dim: int = DIM, fail: bool = False):
        self.dim = dim
        self.fail = fail
        self.calls: list[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, **kwargs):
        self.calls.append({"texts": list(texts), **kwargs})
        if self.fail:
            raise RuntimeError("out of memory")
        rows = np.array([vector_for(t, self.dim) for t in texts])
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


async def test_sentence_transformer_embeds_with_batch_size_and_normalization():
    fake = FakeSentenceTransformer()
    model = SentenceTransformerEmbeddingModel(dimension=DIM, batch_size=4, model=fake)

    vectors = await model.embed_documents(["a", "bb"])
    query = await model.embed_query("q")

    assert len(vectors) == 2 and all(len(v) == DIM and is_unit(v) for v in vectors)
    assert all(isinstance(x, float) for x in query)
    assert fake.calls[0]["batch_size"] == 4
    assert fake.calls[0]["normalize_embeddings"] is True


def test_sentence_transformer_dimension_mismatch_is_rejected():
    with pytest.raises(EmbeddingConfigurationError, match="EMBEDDING_DIMENSION"):
        SentenceTransformerEmbeddingModel(dimension=768, model=FakeSentenceTransformer(384))


async def test_sentence_transformer_encode_failure_is_wrapped():
    model = SentenceTransformerEmbeddingModel(
        dimension=DIM, model=FakeSentenceTransformer(fail=True)
    )
    with pytest.raises(EmbeddingAPIError, match="encoding failed"):
        await model.embed_documents(["a"])


async def test_sentence_transformer_load_failure_is_wrapped(monkeypatch):
    def fail_load(*_args, **_kwargs):
        raise OSError("model not found")

    fake_module = SimpleNamespace(SentenceTransformer=fail_load)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    model = SentenceTransformerEmbeddingModel(model_name="missing/model", dimension=DIM)
    with pytest.raises(EmbeddingAPIError, match="could not load"):
        await model.embed_query("q")


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def make_settings(**overrides) -> Settings:
    values = {
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "g-key",
        "OPENAI_API_KEY": None,
        "EMBEDDING_PROVIDER": None,
        "EMBEDDING_MODEL": "gemini-embedding-001",
        "EMBEDDING_DIMENSION": 768,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_factory_defaults_to_llm_provider_gemini():
    model = get_embedding_model(make_settings(EMBEDDING_BATCH_SIZE=50))
    assert isinstance(model, GeminiEmbeddingModel)
    assert model.dimension == 768
    assert model.model_name == "gemini-embedding-001"
    assert model.batch_size == 50


def test_factory_embedding_provider_overrides_llm_provider():
    model = get_embedding_model(
        make_settings(
            EMBEDDING_PROVIDER="openai",
            OPENAI_API_KEY="o-key",
            EMBEDDING_MODEL="text-embedding-3-small",
        )
    )
    assert isinstance(model, OpenAIEmbeddingModel)
    assert model.dimension == 768


def test_factory_local_provider_does_not_load_model():
    model = get_embedding_model(
        make_settings(
            EMBEDDING_PROVIDER="local",
            EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
            EMBEDDING_DIMENSION=384,
        )
    )
    assert isinstance(model, SentenceTransformerEmbeddingModel)
    assert model._model is None


def test_factory_errors():
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
        get_embedding_model(make_settings(GEMINI_API_KEY=None))
    with pytest.raises(EmbeddingConfigurationError, match="unknown"):
        get_embedding_model(make_settings(EMBEDDING_PROVIDER="cohere"))


# --------------------------------------------------------------------------- #
# Task 6.5: sentence-transformers embedding generation
# --------------------------------------------------------------------------- #


def install_fake_sentence_transformers(monkeypatch, dim: int = DIM):
    """Replace the sentence_transformers module so no model is downloaded."""
    loads: list[dict] = []

    def factory(model_name, device=None):
        loads.append({"model_name": model_name, "device": device})
        return FakeSentenceTransformer(dim)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    return loads


async def test_sentence_transformer_loads_model_lazily_once(monkeypatch):
    import asyncio

    loads = install_fake_sentence_transformers(monkeypatch)
    model = SentenceTransformerEmbeddingModel(
        model_name="sentence-transformers/all-MiniLM-L6-v2", dimension=DIM, device="cpu"
    )
    assert loads == []

    results = await asyncio.gather(
        model.embed_documents(["alpha", "beta"]),
        model.embed_query("gamma"),
        model.embed_documents(["delta"]),
    )

    assert loads == [
        {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "device": "cpu"}
    ]
    assert [len(results[0]), len(results[2])] == [2, 1]
    assert len(results[1]) == DIM


async def test_sentence_transformer_vectors_match_inputs_in_order():
    fake = FakeSentenceTransformer()
    model = SentenceTransformerEmbeddingModel(dimension=DIM, model=fake)
    texts = [f"chunk {'x' * i}" for i in range(10)]

    vectors = await model.embed_documents(texts)

    assert fake.calls[0]["texts"] == texts
    assert len(vectors) == len(texts)
    for text, vector in zip(texts, vectors):
        expected = np.array(vector_for(text))
        expected = expected / np.linalg.norm(expected)
        assert vector == pytest.approx(expected.tolist())
        assert is_unit(vector)
    # Same text gives the same vector; documents and queries share a space.
    assert await model.embed_query(texts[3]) == pytest.approx(vectors[3])


async def test_sentence_transformer_empty_and_blank_input():
    fake = FakeSentenceTransformer()
    model = SentenceTransformerEmbeddingModel(dimension=DIM, model=fake)
    assert await model.embed_documents([]) == []
    with pytest.raises(ValueError):
        await model.embed_documents(["ok", "  "])
    with pytest.raises(ValueError):
        await model.embed_query("")
    with pytest.raises(TypeError):
        await model.embed_documents("not a list")
    assert fake.calls == []


async def test_sentence_transformer_wrong_output_shape_is_an_error():
    class ShortRows(FakeSentenceTransformer):
        def encode(self, texts, **kwargs):
            return super().encode(texts, **kwargs)[:, : DIM - 1]

    model = SentenceTransformerEmbeddingModel(dimension=DIM, model=ShortRows())
    with pytest.raises(EmbeddingAPIError, match="wrong shape"):
        await model.embed_documents(["a"])


async def test_sentence_transformer_loaded_model_dimension_is_checked(monkeypatch):
    install_fake_sentence_transformers(monkeypatch, dim=DIM * 2)
    model = SentenceTransformerEmbeddingModel(dimension=DIM)
    with pytest.raises(EmbeddingConfigurationError, match="EMBEDDING_DIMENSION"):
        await model.embed_query("q")


@pytest.mark.parametrize("kwargs", [{"dimension": 0}, {"batch_size": 0}])
def test_sentence_transformer_rejects_bad_config(kwargs):
    with pytest.raises(EmbeddingConfigurationError):
        SentenceTransformerEmbeddingModel(**kwargs)
