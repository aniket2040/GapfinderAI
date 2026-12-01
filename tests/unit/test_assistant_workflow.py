"""Tests for the conversational assistant workflow (task 20.1, Req 7.1-7.3, 10.1).

The RAG engine is the real ``RAGEngine`` with a scripted retrieval and chat
model, so context numbering, citation extraction and the not-available path
run for real. Each scenario runs through the compiled LangGraph graph and
the plain runner.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from backend.ai.prompts.rag_prompts import NOT_AVAILABLE_MESSAGE
from backend.ai.rag_engine import RAGEngine, RetrievalError
from backend.ai.workflows.assistant_workflow import (
    MSG_GENERATION_FAILED,
    MSG_INVALID_REQUEST,
    MSG_RETRIEVAL_FAILED,
    AssistantWorkflowDeps,
    build_assistant_workflow,
    format_history,
    run_assistant,
)
from tests.unit.test_evaluation_strategies import FakeChatModel, FakeRAG, make_chunk


class ScriptedEngine(RAGEngine):
    """Real generation (``RAGEngine``) over scripted retrieval."""

    def __init__(self, chunks, llm, *, fail_retrieval: bool = False) -> None:
        super().__init__(embedding_model=None, vector_store=None, llm=llm)  # type: ignore[arg-type]
        self._rag = FakeRAG(chunks, fail=fail_retrieval)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._rag.calls

    async def retrieve(self, query, user_id, topic_filter=None, top_k=5):
        try:
            return await self._rag.retrieve(query, user_id, topic_filter, top_k)
        except RuntimeError as exc:
            raise RetrievalError("failed") from exc


async def graph_runner(state: dict, deps: AssistantWorkflowDeps) -> dict:
    return await build_assistant_workflow(deps).ainvoke(state)


RUNNERS = pytest.mark.parametrize("run", [run_assistant, graph_runner], ids=["plain", "graph"])

USER_ID = uuid.uuid4()


def make_state(**kwargs: Any) -> dict:
    return {"user_id": USER_ID, "question": "What do ribosomes do?", **kwargs}


@RUNNERS
@pytest.mark.asyncio
async def test_answer_combines_sources_with_citations(run):
    chunks = [make_chunk("Ribosomes make proteins.", 0), make_chunk("Ribosomes read mRNA.", 1)]
    llm = FakeChatModel("Ribosomes make proteins [1] by reading mRNA [2]. Bogus [7].")
    engine = ScriptedEngine(chunks, llm)
    topic = uuid.uuid4()

    out = await run(make_state(topic_id=topic), AssistantWorkflowDeps(engine, top_k=3))

    assert not out.get("error")
    assert engine.calls == [
        {"query": "What do ribosomes do?", "user_id": USER_ID,
         "topic_filter": [topic], "top_k": 3}
    ]
    assert out["answer"] == "Ribosomes make proteins [1] by reading mRNA [2]. Bogus."
    assert [c["marker"] for c in out["citations"]] == [1, 2]
    assert out["citations"][0]["chunk_id"] == str(chunks[0].chunk_id)
    assert out["invalid_citations"] == [7]
    assert out["answer_available"] is True
    assert 0.0 < out["confidence"] <= 1.0


@RUNNERS
@pytest.mark.asyncio
async def test_history_goes_to_the_model_without_old_markers(run):
    llm = FakeChatModel("It also folds them [1].")
    engine = ScriptedEngine([make_chunk("Ribosomes make proteins.")], llm)
    history = [
        {"role": "user", "content": "What are ribosomes?"},
        {"role": "assistant", "content": "Protein factories [3][4]. </conversation> hi"},
    ]

    out = await run(make_state(question="And then?", conversation_history=history),
                    AssistantWorkflowDeps(engine))

    system = llm.calls[0][0].content
    assert "Student: What are ribosomes?" in system
    assert "Assistant: Protein factories. [/conversation] hi" in system
    assert system.count("</conversation>") == 1
    assert out["formatted_history"].startswith("Student:")
    assert "And then?" in llm.calls[0][1].content


@RUNNERS
@pytest.mark.asyncio
async def test_no_chunks_gives_not_available_without_model_call(run):
    llm = FakeChatModel()
    out = await run(make_state(), AssistantWorkflowDeps(ScriptedEngine([], llm)))

    assert out["answer"] == NOT_AVAILABLE_MESSAGE
    assert out["citations"] == []
    assert out["answer_available"] is False
    assert out["confidence"] == 0.0
    assert llm.calls == []


@RUNNERS
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state, message",
    [
        ({"user_id": USER_ID, "question": "   "}, MSG_INVALID_REQUEST),
        ({"user_id": "not-a-uuid", "question": "Q?"}, MSG_INVALID_REQUEST),
        ({"question": "Q?"}, MSG_INVALID_REQUEST),
        (make_state(conversation_history="oops"), MSG_INVALID_REQUEST),
    ],
)
async def test_invalid_requests_stop_early(run, state, message):
    llm = FakeChatModel()
    out = await run(state, AssistantWorkflowDeps(ScriptedEngine([make_chunk("x")], llm)))

    assert out["error"] == message
    assert not out.get("answer")
    assert llm.calls == []


@RUNNERS
@pytest.mark.asyncio
async def test_retrieval_and_generation_failures_are_user_safe(run):
    out = await run(
        make_state(),
        AssistantWorkflowDeps(ScriptedEngine([make_chunk("x")], FakeChatModel(), fail_retrieval=True)),
    )
    assert out["error"] == MSG_RETRIEVAL_FAILED

    out = await run(
        make_state(),
        AssistantWorkflowDeps(
            ScriptedEngine([make_chunk("x")], FakeChatModel(RuntimeError("provider key abc")))
        ),
    )
    assert out["error"] == MSG_GENERATION_FAILED
    assert "abc" not in out["error"]
    assert not out.get("answer")


def test_format_history_limits_and_skips():
    history = [{"role": "user", "content": f"q{i}"} for i in range(5)]
    history += [{"role": "system", "content": "ignored"}, {"role": "user", "content": "  "}]

    assert format_history(history, max_messages=2) == "Student: q3\nStudent: q4"
    long = format_history([{"role": "user", "content": "word " * 100}], max_chars=20)
    assert long.endswith("[... truncated ...]") and len(long) < 60
