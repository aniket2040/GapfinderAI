"""Topic extraction LangGraph workflow (design: "LangGraph Workflow: Topic
Extraction and Mapping", first half).

Graph::

    parse_document -> extract_topics -> build_hierarchy -> save_topics -> END

Any node that fails sets ``error`` in the state and the graph ends right
after it. ``error`` holds a message that is safe to show to users; details
are only logged (Req 10.7).

* ``parse_document_node`` loads the syllabus ``Document``, reads the stored
  file and extracts its text, plus a heading outline used as context for
  the hierarchy step.
* ``extract_topics_with_llm`` asks the LLM for a flat topic list.
* ``build_topic_hierarchy_node`` asks the LLM to arrange the topics into a
  tree, then checks and repairs the reply: unknown names are dropped,
  missing topics become roots, cycles are broken and levels and paths are
  recomputed. If the LLM reply is unusable, the tree is built from the
  syllabus section numbers ("2.1" goes under "2").
* ``save_topics_to_db`` writes the tree as ``Topic`` rows in one
  transaction.

Content-to-topic mapping (the second half of the design graph) lives in
``topic_mapping_workflow.py``.

Collaborators (database session, file storage, chat model) are passed to
``build_topic_extraction_workflow``, so tests can use fakes.

Requirements: 2.1, 2.3 (hierarchical topics with parent-child links),
10.1 (LangGraph orchestration).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.prompts.topic_prompts import (
    DEFAULT_MAX_SYLLABUS_CHARS,
    ExtractedTopic,
    PromptResponseError,
    TopicExtractionResult,
    TopicHierarchyResult,
    build_topic_extraction_messages,
    build_topic_hierarchy_messages,
    parse_llm_json,
)
from backend.ai.gap.recommendations import fetch_topic_hierarchy
from backend.core.logging import get_logger
from backend.infrastructure.file_storage import IFileStorage, StorageError
from backend.infrastructure.text_extraction import (
    TextExtractionError,
    extract_text_from_bytes,
)
from backend.models.document import Document, DocumentType
from backend.models.topic import Topic

logger = get_logger(__name__)

PATH_SEPARATOR = " > "

# User-facing error messages stored in ``TopicMappingState.error``.
MSG_INVALID_DOCUMENT_ID = "The syllabus document id is not valid."
MSG_DOCUMENT_NOT_FOUND = "The syllabus document was not found."
MSG_NOT_SYLLABUS = "Topics can only be extracted from a syllabus document."
MSG_STORAGE = "The syllabus file could not be read. Please upload it again."
MSG_NO_TEXT = "No text could be found in the syllabus."
MSG_LLM_FAILED = "Topic extraction failed. Please try again later."
MSG_NO_TOPICS = "No syllabus topics could be found in this document."
MSG_SAVE_FAILED = "The extracted topics could not be saved. Please try again later."


# --------------------------------------------------------------------------- #
# State and collaborators
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PlannedTopic:
    """A topic placed in the validated hierarchy, ready to be saved."""

    name: str
    level: int
    full_path: str
    parent: Optional[str] = None  # parent topic name
    description: Optional[str] = None
    importance: float = 1.0
    source_section: Optional[str] = None


class TopicMappingState(TypedDict, total=False):
    """State passed between the topic extraction nodes."""

    # Input
    document_id: str
    # Set by parse_document from the document owner
    user_id: str
    document_text: str
    syllabus_outline: str
    # Set by extract_topics
    subject: Optional[str]
    extracted_topics: list[ExtractedTopic]
    # Set by build_hierarchy; parents always come before their children
    topic_hierarchy: list[PlannedTopic]
    hierarchy_source: str  # "llm" or "fallback"
    # Set by save_topics, in ``topic_hierarchy`` order
    saved_topic_ids: list[str]
    # User-safe error message; the graph stops when it is set
    error: Optional[str]


class ChatModel(Protocol):
    """The part of a LangChain chat model the workflow uses."""

    async def ainvoke(self, input: Sequence[BaseMessage], **kwargs: Any) -> Any: ...


@dataclass
class TopicWorkflowDeps:
    session: AsyncSession
    storage: IFileStorage
    llm: ChatModel
    # Extra attempts after an unparseable LLM reply
    llm_retries: int = 1
    max_syllabus_chars: int = DEFAULT_MAX_SYLLABUS_CHARS


# --------------------------------------------------------------------------- #
# Node: parse_document
# --------------------------------------------------------------------------- #

_HEADING_RE = re.compile(
    r"""^(
        (unit|module|chapter|part|section|week|topic|lecture)\s+[\dIVXLC]+\b.*
        | \d+(\.\d+)*[.)]?\s+\S.*
        | [IVXLC]+[.)]\s+\S.*
    )$""",
    re.IGNORECASE | re.VERBOSE,
)
_MAX_HEADING_CHARS = 120


def extract_outline(text: str) -> str:
    """Return the lines of ``text`` that look like syllabus headings.

    Numbered lines ("2.1 Limits"), "Unit 3: ..." style lines, short lines
    ending with ":" and short all-caps lines are treated as headings.
    """
    headings: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or len(line) > _MAX_HEADING_CHARS:
            continue
        letters = [c for c in line if c.isalpha()]
        is_caps = len(letters) >= 3 and all(c.isupper() for c in letters)
        if _HEADING_RE.match(line) or line.endswith(":") or is_caps:
            headings.append(line)
    return "\n".join(headings)


async def parse_document_node(
    state: TopicMappingState, deps: TopicWorkflowDeps
) -> TopicMappingState:
    """Load the syllabus document and extract its text and outline."""
    try:
        document_id = uuid.UUID(str(state.get("document_id")))
    except ValueError:
        return {"error": MSG_INVALID_DOCUMENT_ID}

    document = await deps.session.get(Document, document_id)
    if document is None:
        return {"error": MSG_DOCUMENT_NOT_FOUND}
    if document.document_type != DocumentType.SYLLABUS:
        return {"error": MSG_NOT_SYLLABUS}

    text = state.get("document_text") or ""
    if not text.strip():
        try:
            data = await deps.storage.download(document.file_path)
        except (StorageError, OSError):
            logger.exception("Could not read syllabus file for document %s", document_id)
            return {"error": MSG_STORAGE}
        try:
            text = extract_text_from_bytes(
                data, filename=document.file_name, content_type=document.mime_type
            )
        except TextExtractionError as exc:
            logger.info("Syllabus text extraction failed for %s: %s", document_id, exc.code)
            return {"error": exc.message}
    text = text.strip()
    if not text:
        return {"error": MSG_NO_TEXT}

    return {
        "document_id": str(document_id),
        "user_id": str(document.user_id),
        "document_text": text,
        "syllabus_outline": extract_outline(text),
    }


# --------------------------------------------------------------------------- #
# Node: extract_topics
# --------------------------------------------------------------------------- #


def _message_text(reply: Any) -> str:
    """Text of a chat model reply (``AIMessage``, plain string or content parts)."""
    content = getattr(reply, "content", reply)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


async def _invoke_and_parse(deps: TopicWorkflowDeps, messages, schema):
    """Call the LLM and parse its reply, retrying on unparseable replies.

    Raises the last ``PromptResponseError`` when every attempt fails. Other
    exceptions (provider errors) propagate immediately.
    """
    last_error: Optional[PromptResponseError] = None
    for _ in range(max(0, deps.llm_retries) + 1):
        reply = await deps.llm.ainvoke(messages)
        try:
            return parse_llm_json(_message_text(reply), schema)
        except PromptResponseError as exc:
            last_error = exc
            logger.warning("Unparseable LLM reply for %s: %s", schema.__name__, exc)
    assert last_error is not None
    raise last_error


def _name_key(name: str) -> str:
    return " ".join(name.split()).casefold()


def dedupe_topics(topics: Sequence[ExtractedTopic]) -> list[ExtractedTopic]:
    """Drop repeated topic names (case and whitespace insensitive), keeping the first."""
    seen: set[str] = set()
    unique: list[ExtractedTopic] = []
    for topic in topics:
        key = _name_key(topic.name)
        if key not in seen:
            seen.add(key)
            unique.append(topic)
    return unique


async def extract_topics_with_llm(
    state: TopicMappingState, deps: TopicWorkflowDeps
) -> TopicMappingState:
    """Ask the LLM for the flat list of topics in the syllabus."""
    messages = build_topic_extraction_messages(
        state["document_text"], max_chars=deps.max_syllabus_chars
    )
    try:
        result: TopicExtractionResult = await _invoke_and_parse(
            deps, messages, TopicExtractionResult
        )
    except Exception:
        logger.exception("Topic extraction LLM call failed for %s", state.get("document_id"))
        return {"error": MSG_LLM_FAILED}

    topics = dedupe_topics(result.topics)
    if not topics:
        return {"error": MSG_NO_TOPICS}
    return {"subject": result.subject, "extracted_topics": topics}


# --------------------------------------------------------------------------- #
# Node: build_hierarchy
# --------------------------------------------------------------------------- #


def assemble_hierarchy(
    topics: Sequence[ExtractedTopic], parents: dict[str, Optional[str]]
) -> list[PlannedTopic]:
    """Build a valid tree from ``topics`` and a proposed name -> parent map.

    Keys of ``parents`` and its values are topic names; matching is case and
    whitespace insensitive. Proposed parents that are unknown, the topic
    itself, or that would create a cycle are discarded, making the topic a
    root. Every topic appears exactly once; parents come before children and
    siblings keep their order in ``topics``.
    """
    by_key = {_name_key(t.name): t for t in topics}
    parent_of: dict[str, Optional[str]] = {}
    for key in by_key:
        proposed = parents.get(key)
        proposed_key = _name_key(proposed) if proposed else None
        parent_of[key] = (
            proposed_key if proposed_key in by_key and proposed_key != key else None
        )

    # Break cycles: walk up from each topic; on revisiting a node, cut its link.
    for start in by_key:
        seen = {start}
        node = start
        while parent_of[node] is not None:
            parent = parent_of[node]
            if parent in seen:
                parent_of[node] = None
                break
            seen.add(parent)
            node = parent

    children: dict[Optional[str], list[str]] = {}
    for key in by_key:  # dict order == input order
        children.setdefault(parent_of[key], []).append(key)

    planned: list[PlannedTopic] = []

    def visit(key: str, level: int, parent_path: Optional[str]) -> None:
        topic = by_key[key]
        path = f"{parent_path}{PATH_SEPARATOR}{topic.name}" if parent_path else topic.name
        parent_key = parent_of[key]
        planned.append(
            PlannedTopic(
                name=topic.name,
                level=level,
                full_path=path,
                parent=by_key[parent_key].name if parent_key else None,
                description=topic.description,
                importance=topic.importance,
                source_section=topic.source_section,
            )
        )
        for child in children.get(key, []):
            visit(child, level + 1, path)

    for root in children.get(None, []):
        visit(root, 1, None)
    return planned


_SECTION_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)*)")


def parents_from_sections(topics: Sequence[ExtractedTopic]) -> dict[str, Optional[str]]:
    """Propose parents from dotted section numbers: "2.1.3" under "2.1" under "2".

    Topics without a section number, or whose parent section is not among the
    topics, get no parent.
    """
    by_section: dict[str, str] = {}
    numbers: dict[str, Optional[str]] = {}
    for topic in topics:
        match = _SECTION_NUMBER_RE.search(topic.source_section or "")
        number = match.group(1) if match else None
        numbers[_name_key(topic.name)] = number
        if number and number not in by_section:
            by_section[number] = topic.name

    parents: dict[str, Optional[str]] = {}
    for key, number in numbers.items():
        parent = None
        while number and "." in number:
            number = number.rsplit(".", 1)[0]
            if number in by_section:
                parent = by_section[number]
                break
        parents[key] = parent
    return parents


async def build_topic_hierarchy_node(
    state: TopicMappingState, deps: TopicWorkflowDeps
) -> TopicMappingState:
    """Arrange the extracted topics into a validated parent-child tree."""
    topics = state["extracted_topics"]
    messages = build_topic_hierarchy_messages(
        topics,
        subject=state.get("subject"),
        syllabus_outline=state.get("syllabus_outline"),
        max_outline_chars=deps.max_syllabus_chars,
    )
    try:
        result: TopicHierarchyResult = await _invoke_and_parse(
            deps, messages, TopicHierarchyResult
        )
        parents = {_name_key(node.name): node.parent for node in result.topics}
        source = "llm"
    except Exception:
        logger.exception(
            "Hierarchy LLM call failed for %s; using section numbers",
            state.get("document_id"),
        )
        parents = parents_from_sections(topics)
        source = "fallback"

    return {
        "topic_hierarchy": assemble_hierarchy(topics, parents),
        "hierarchy_source": source,
    }


# --------------------------------------------------------------------------- #
# Node: save_topics
# --------------------------------------------------------------------------- #


async def save_topics_to_db(
    state: TopicMappingState, deps: TopicWorkflowDeps
) -> TopicMappingState:
    """Save the hierarchy as ``Topic`` rows in one transaction.

    Re-running extraction on the same syllabus is idempotent: a topic whose
    ``full_path`` (case insensitive) matches an existing topic of that
    syllabus updates it in place, so its quiz questions, study history and
    content mappings are kept. Existing topics that are no longer extracted
    are left untouched.
    """
    session = deps.session
    document_id = uuid.UUID(state["document_id"])
    user_id = uuid.UUID(state["user_id"])
    source = state.get("hierarchy_source", "llm")

    try:
        existing_rows = (
            await session.execute(
                select(Topic).where(Topic.syllabus_document_id == document_id)
            )
        ).scalars()
        existing = {_name_key(t.full_path or t.name): t for t in existing_rows}

        ids_by_path: dict[str, uuid.UUID] = {}
        saved_ids: list[str] = []
        for planned in state["topic_hierarchy"]:
            path_key = _name_key(planned.full_path)
            parent_id = None
            if planned.parent is not None:
                parent_path = planned.full_path.rsplit(PATH_SEPARATOR, 1)[0]
                parent_id = ids_by_path[_name_key(parent_path)]

            row = existing.get(path_key)
            if row is None:
                row = Topic(id=uuid.uuid4(), user_id=user_id, syllabus_document_id=document_id)
                session.add(row)
            row.name = planned.name
            row.parent_topic_id = parent_id
            row.hierarchy_level = planned.level
            row.full_path = planned.full_path
            row.description = planned.description
            row.importance = planned.importance
            row.metadata_ = {
                **(row.metadata_ or {}),
                "source_section": planned.source_section,
                "extraction_method": source,
            }
            ids_by_path[path_key] = row.id
            saved_ids.append(str(row.id))

        await session.commit()
    except Exception:
        logger.exception("Saving topics failed for document %s", document_id)
        await session.rollback()
        return {"error": MSG_SAVE_FAILED}

    # After the commit, so a concurrent reader cannot re-cache the old tree.
    # Never fails: an unreachable cache just expires the entry by TTL.
    await fetch_topic_hierarchy.invalidate(user_id)

    logger.info("Saved %d topics for syllabus %s", len(saved_ids), document_id)
    return {"saved_topic_ids": saved_ids}


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #

NODE_SEQUENCE = (
    ("parse_document", parse_document_node),
    ("extract_topics", extract_topics_with_llm),
    ("build_hierarchy", build_topic_hierarchy_node),
    ("save_topics", save_topics_to_db),
)


def _bind(node, deps: TopicWorkflowDeps):
    async def run(state: TopicMappingState) -> TopicMappingState:
        return await node(state, deps)

    run.__name__ = node.__name__
    return run


def _route_on_error(state: TopicMappingState) -> str:
    return "stop" if state.get("error") else "continue"


def build_topic_extraction_workflow(
    session: AsyncSession,
    storage: IFileStorage,
    llm: ChatModel,
    *,
    llm_retries: int = 1,
    max_syllabus_chars: int = DEFAULT_MAX_SYLLABUS_CHARS,
):
    """Compile the topic extraction graph.

    Run it with ``await graph.ainvoke({"document_id": "<uuid>"})``. The result
    has ``saved_topic_ids`` on success or ``error`` on failure. Passing
    ``document_text`` skips reading the stored file.
    """
    from langgraph.graph import END, StateGraph

    deps = TopicWorkflowDeps(
        session=session,
        storage=storage,
        llm=llm,
        llm_retries=llm_retries,
        max_syllabus_chars=max_syllabus_chars,
    )
    workflow = StateGraph(TopicMappingState)
    for name, node in NODE_SEQUENCE:
        workflow.add_node(name, _bind(node, deps))

    workflow.set_entry_point(NODE_SEQUENCE[0][0])
    for (name, _), (next_name, _) in zip(NODE_SEQUENCE, NODE_SEQUENCE[1:]):
        workflow.add_conditional_edges(
            name, _route_on_error, {"continue": next_name, "stop": END}
        )
    workflow.add_edge(NODE_SEQUENCE[-1][0], END)
    return workflow.compile()
