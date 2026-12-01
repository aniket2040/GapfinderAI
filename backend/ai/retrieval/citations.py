"""Citation extraction and confidence scoring for grounded generation.

Used by ``RAGEngine.generate_with_citations`` (design: "3. RAG Engine
Component", Generation Pipeline steps 4 and 5). The context sent to the LLM
numbers retrieved chunks ``[1]..[n]`` (``backend.ai.prompts.rag_prompts``);
this module maps the markers in the answer back to those chunks.

Citation markers
----------------
Recognised forms: ``[1]``, ``[1][2]`` (adjacent markers), ``[1, 3]`` and
``[1; 3]``. A number that does not match a provided chunk (0, or above
``n``) is an invalid citation: it is removed from the answer text and
recorded in ``GeneratedResponse.invalid_citations``. A group with valid and
invalid numbers keeps only the valid ones (``[1, 9]`` becomes ``[1]``).

Confidence
----------
``compute_confidence`` returns a heuristic in [0, 1]:

* Not-available answer (contains ``NOT_AVAILABLE_PHRASE``) with no valid
  citation: ``0.0``.
* Answer with no valid citation: ``NO_CITATION_WEIGHT * max_score`` where
  ``max_score`` is the best retrieval score among all provided chunks. The
  answer is not grounded, so this stays at or below 0.1.
* Otherwise::

      support  = mean retrieval score of the distinct cited chunks
      coverage = cited sentences / sentences in the answer
      base     = SUPPORT_WEIGHT * support + COVERAGE_WEIGHT * coverage
      penalty  = 1 - INVALID_PENALTY_WEIGHT * invalid / (valid + invalid)
      confidence = base * penalty  (* PARTIAL_ANSWER_FACTOR if the answer
                                      also says part is not available)

  with ``SUPPORT_WEIGHT = 0.6``, ``COVERAGE_WEIGHT = 0.4``,
  ``INVALID_PENALTY_WEIGHT = 0.5`` and ``PARTIAL_ANSWER_FACTOR = 0.5``.
  ``valid`` and ``invalid`` count marker numbers as written by the model.
  Retrieval scores are clamped to [0, 1].

Sentences are split on ``.``, ``!``, ``?`` and line breaks. A piece made up
only of markers (``"... end. [2]"``) is joined to the sentence before it,
and pieces without letters or digits (dividers, bullets) are not counted.

Requirements: 3.2, 7.3 (citations to source sections), 11.1 and 11.5
(transparency, confidence scores for generated content).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from backend.ai.prompts.rag_prompts import NOT_AVAILABLE_PHRASE
from backend.ai.retrieval.types import RetrievedChunk

SUPPORT_WEIGHT = 0.6
COVERAGE_WEIGHT = 0.4
INVALID_PENALTY_WEIGHT = 0.5
PARTIAL_ANSWER_FACTOR = 0.5
NO_CITATION_WEIGHT = 0.1

DEFAULT_SNIPPET_CHARS = 240

# One marker group: "[1]", "[1, 3]", "[1;3]". Digits only, so markdown
# links ("[text](url)") and footnote names are not matched.
_MARKER_RE = re.compile(r"\[\s*(\d{1,4}(?:\s*[,;]\s*\d{1,4})*)\s*\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_ALNUM_RE = re.compile(r"[^\W_]")


@dataclass(frozen=True)
class Citation:
    """A source chunk cited in a generated answer.

    ``marker`` is the ``[n]`` number used in the answer text. ``snippet`` is
    the start of the chunk text, for display next to the answer.
    """

    marker: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    file_name: Optional[str]
    chunk_index: Optional[int]
    snippet: str
    relevance_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedResponse:
    """A generated answer with its citations and confidence.

    ``text`` has invalid markers removed; ``raw_text`` is the model output
    as received. ``citations`` are ordered by first appearance in the
    answer, one per distinct marker. ``answer_available`` is False when the
    answer says the information is not in the materials and cites nothing.
    """

    text: str
    citations: tuple[Citation, ...]
    confidence: float
    invalid_citations: tuple[int, ...] = ()
    answer_available: bool = True
    raw_text: str = ""


@dataclass(frozen=True)
class CitationExtraction:
    """Result of ``extract_citations``."""

    text: str
    valid_markers: tuple[int, ...]  # distinct, first-appearance order
    invalid_markers: tuple[int, ...]  # distinct, first-appearance order
    valid_count: int  # marker numbers as written, with repeats
    invalid_count: int


def _parse_group(group: str) -> list[int]:
    return [int(n) for n in re.split(r"\s*[,;]\s*", group.strip())]


def extract_citations(text: str, num_chunks: int) -> CitationExtraction:
    """Find ``[n]`` markers in ``text`` and drop those outside ``1..num_chunks``."""
    valid: dict[int, None] = {}
    invalid: dict[int, None] = {}
    counts = {"valid": 0, "invalid": 0}

    def replace(match: re.Match[str]) -> str:
        numbers = _parse_group(match.group(1))
        kept = []
        for n in numbers:
            if 1 <= n <= num_chunks:
                valid.setdefault(n, None)
                counts["valid"] += 1
                kept.append(n)
            else:
                invalid.setdefault(n, None)
                counts["invalid"] += 1
        if len(kept) == len(numbers):
            return match.group(0)
        if not kept:
            return ""
        return "[" + ", ".join(str(n) for n in kept) + "]"

    cleaned = _MARKER_RE.sub(replace, text)
    if invalid:
        # Removing a marker can leave "word ." or double spaces behind.
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    return CitationExtraction(
        text=cleaned.strip(),
        valid_markers=tuple(valid),
        invalid_markers=tuple(invalid),
        valid_count=counts["valid"],
        invalid_count=counts["invalid"],
    )


def make_snippet(content: str, max_chars: int = DEFAULT_SNIPPET_CHARS) -> str:
    """Start of ``content`` on one line, cut at a word boundary."""
    text = " ".join(content.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space > max_chars // 2:
        cut = cut[:space]
    return cut.rstrip() + "..."


def build_citations(
    markers: Sequence[int],
    chunks: Sequence[RetrievedChunk],
    snippet_chars: int = DEFAULT_SNIPPET_CHARS,
) -> tuple[Citation, ...]:
    """Map valid markers (1-based) to ``Citation`` objects."""
    citations = []
    for marker in markers:
        chunk = chunks[marker - 1]
        file_name = chunk.metadata.get("file_name")
        citations.append(
            Citation(
                marker=marker,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                file_name=str(file_name) if file_name else None,
                chunk_index=chunk.chunk_index,
                snippet=make_snippet(chunk.content, snippet_chars),
                relevance_score=_clamp(chunk.score),
                metadata={
                    key: chunk.metadata[key]
                    for key in ("document_type", "retrieval_method")
                    if key in chunk.metadata
                },
            )
        )
    return tuple(citations)


def says_not_available(text: str) -> bool:
    """Whether ``text`` states the information is not in the materials."""
    normalized = " ".join(text.lower().split())
    return NOT_AVAILABLE_PHRASE in normalized


def citation_coverage(text: str) -> float:
    """Fraction of sentences in ``text`` that contain a citation marker."""
    sentences: list[str] = []
    for piece in _SENTENCE_SPLIT_RE.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if sentences and not _ALNUM_RE.search(_MARKER_RE.sub("", piece)):
            sentences[-1] = f"{sentences[-1]} {piece}"
            continue
        sentences.append(piece)
    counted = [s for s in sentences if _ALNUM_RE.search(_MARKER_RE.sub("", s))]
    if not counted:
        return 0.0
    cited = sum(1 for s in counted if _MARKER_RE.search(s))
    return cited / len(counted)


def compute_confidence(
    extraction: CitationExtraction, chunks: Sequence[RetrievedChunk]
) -> float:
    """Heuristic confidence in [0, 1]; see the module docstring for the formula."""
    not_available = says_not_available(extraction.text)
    if not extraction.valid_markers:
        if not_available or not chunks:
            return 0.0
        best = max(_clamp(c.score) for c in chunks)
        return round(NO_CITATION_WEIGHT * best, 4)

    cited_ids: dict[uuid.UUID, float] = {}
    for marker in extraction.valid_markers:
        chunk = chunks[marker - 1]
        cited_ids.setdefault(chunk.chunk_id, _clamp(chunk.score))
    support = sum(cited_ids.values()) / len(cited_ids)
    coverage = citation_coverage(extraction.text)
    base = SUPPORT_WEIGHT * support + COVERAGE_WEIGHT * coverage

    total = extraction.valid_count + extraction.invalid_count
    penalty = 1.0 - INVALID_PENALTY_WEIGHT * (extraction.invalid_count / total)
    confidence = base * penalty
    if not_available:
        confidence *= PARTIAL_ANSWER_FACTOR
    return round(_clamp(confidence), 4)


def _clamp(value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if value != value:  # NaN
        return 0.0
    return min(1.0, max(0.0, value))
