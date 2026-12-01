"""Text chunking strategies for retrieval (RAG).

Extracted document text is split into overlapping chunks before embedding.
``IChunkingStrategy`` is the seam; ``RecursiveChunkingStrategy`` is the
default implementation:

1. The text is split recursively, coarsest boundary first: paragraphs,
   lines, sentences, words, and finally characters. A piece is only split
   further when it alone exceeds the chunk size, so sentences are kept whole
   unless a single sentence is longer than a chunk.
2. The pieces are merged greedily into chunks of at most ``chunk_size``
   tokens. Each new chunk starts with the trailing pieces of the previous
   chunk (at most ``chunk_overlap`` tokens), so overlap also falls on
   sentence boundaries.

Chunks are slices of the original text and carry their character offsets.
Token counts use tiktoken when available and fall back to an approximate
counter otherwise.

Requirements: 1.2 (uploaded notes are chunked for retrieval),
3.1 (questions are generated from retrieved chunks).
"""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Token counting
# --------------------------------------------------------------------------- #


class ITokenCounter(ABC):
    """Counts tokens the way the embedding/LLM side will see them."""

    @abstractmethod
    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""


class TiktokenTokenCounter(ITokenCounter):
    """Counts tokens with a tiktoken encoding (``cl100k_base`` by default)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken

        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))


_APPROX_TOKEN = re.compile(r"\w+|[^\w\s]")


class ApproximateTokenCounter(ITokenCounter):
    """Counts words and punctuation marks as tokens. Needs no dependencies."""

    def count(self, text: str) -> int:
        return len(_APPROX_TOKEN.findall(text))


def get_token_counter(encoding_name: str = "cl100k_base") -> ITokenCounter:
    """Return a tiktoken counter, or the approximate counter if unavailable.

    tiktoken downloads encodings on first use, so it can fail offline.
    """
    try:
        return TiktokenTokenCounter(encoding_name)
    except Exception as exc:  # ImportError, network or unknown-encoding errors
        logger.warning(
            "tiktoken unavailable; using approximate token counts",
            extra={"encoding": encoding_name, "error": repr(exc)},
        )
        return ApproximateTokenCounter()


# --------------------------------------------------------------------------- #
# Chunks and the strategy interface
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a document's text.

    ``content == source_text[start_char:end_char]``. Fields mirror
    ``backend.models.document.ContentChunk``.
    """

    content: str
    chunk_index: int
    token_count: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """SHA-256 hex digest of ``content`` (``ContentChunk.content_hash``)."""
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


class IChunkingStrategy(ABC):
    """Splits document text into chunks for embedding and retrieval."""

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        """Split ``text`` into chunks.

        ``metadata`` (e.g. document id, source type) is copied onto every
        chunk. Returns an empty list for empty or whitespace-only text.
        """


# --------------------------------------------------------------------------- #
# Recursive strategy
# --------------------------------------------------------------------------- #

Span = tuple[int, int]  # [start, end) character offsets into the source text
Splitter = Callable[[str, int, int], list[Span]]

# Sentence end: ., ! or ? (optionally followed by closing quotes/brackets),
# then whitespace, then something that starts a sentence. Requiring an
# uppercase letter, digit, quote or bracket next avoids splitting "e.g. the".
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+(?=[A-Z0-9\"'\u201c\u2018(\[])"
)
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n\s*")
_LINE_BREAK = re.compile(r"\n\s*")
_WORD_BREAK = re.compile(r"\s+")


def _regex_splitter(pattern: re.Pattern[str]) -> Splitter:
    """Split ``text[start:end]`` after each match; separators stay attached
    to the preceding piece so the pieces cover the whole span."""

    def split(text: str, start: int, end: int) -> list[Span]:
        spans: list[Span] = []
        piece_start = start
        for match in pattern.finditer(text, start, end):
            if match.end() <= piece_start or match.end() >= end:
                continue
            spans.append((piece_start, match.end()))
            piece_start = match.end()
        spans.append((piece_start, end))
        return spans

    return split


DEFAULT_SPLITTERS: tuple[Splitter, ...] = (
    _regex_splitter(_PARAGRAPH_BREAK),
    _regex_splitter(_LINE_BREAK),
    _regex_splitter(_SENTENCE_BREAK),
    _regex_splitter(_WORD_BREAK),
)


class RecursiveChunkingStrategy(IChunkingStrategy):
    """Recursive splitting with token-bounded, sentence-aligned overlap.

    Guarantees, for non-empty input:

    * every chunk has ``1 <= token_count <= chunk_size``;
    * chunks appear in document order and together cover all non-whitespace
      text;
    * consecutive chunks share at most ``chunk_overlap`` tokens, taken from
      whole pieces (sentences, when the text has them).
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        token_counter: Optional[ITokenCounter] = None,
        splitters: Sequence[Splitter] = DEFAULT_SPLITTERS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must not be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.token_counter = token_counter or get_token_counter()
        self._splitters = tuple(splitters)

    # Public API ------------------------------------------------------------

    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        if not text or not text.strip():
            return []
        pieces = [
            span
            for span in self._split(text, 0, len(text), 0)
            if text[span[0] : span[1]].strip()
        ]
        base_metadata = dict(metadata or {})
        chunks: list[Chunk] = []
        for first, last in self._merge(text, pieces):
            start, end = _strip_span(text, pieces[first][0], pieces[last][1])
            content = text[start:end]
            chunks.append(
                Chunk(
                    content=content,
                    chunk_index=len(chunks),
                    token_count=self.token_counter.count(content),
                    start_char=start,
                    end_char=end,
                    metadata=dict(base_metadata),
                )
            )
        return chunks

    # Splitting -------------------------------------------------------------

    def _tokens(self, text: str, start: int, end: int) -> int:
        s, e = _strip_span(text, start, end)
        return self.token_counter.count(text[s:e]) if s < e else 0

    def _split(self, text: str, start: int, end: int, level: int) -> list[Span]:
        """Split a span into pieces of at most ``chunk_size`` tokens."""
        if self._tokens(text, start, end) <= self.chunk_size:
            return [(start, end)]
        if level >= len(self._splitters):
            return self._hard_split(text, start, end)
        parts = self._splitters[level](text, start, end)
        if len(parts) == 1:
            return self._split(text, start, end, level + 1)
        spans: list[Span] = []
        for part_start, part_end in parts:
            spans.extend(self._split(text, part_start, part_end, level + 1))
        return spans

    def _hard_split(self, text: str, start: int, end: int) -> list[Span]:
        """Split by characters when no natural boundary is small enough."""
        spans: list[Span] = []
        while start < end:
            # Largest prefix that fits, found by binary search.
            lo, hi = start + 1, end
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._tokens(text, start, mid) <= self.chunk_size:
                    lo = mid
                else:
                    hi = mid - 1
            spans.append((start, lo))
            start = lo
        return spans

    # Merging ---------------------------------------------------------------

    def _merge(self, text: str, pieces: list[Span]) -> list[tuple[int, int]]:
        """Group consecutive pieces into chunks; returns (first, last) indexes."""

        def tokens(first: int, last: int) -> int:
            return self._tokens(text, pieces[first][0], pieces[last][1])

        groups: list[tuple[int, int]] = []
        first = 0
        n = len(pieces)
        while first < n:
            last = first
            while last + 1 < n and tokens(first, last + 1) <= self.chunk_size:
                last += 1
            groups.append((first, last))
            if last + 1 >= n:
                break
            # Start the next chunk with trailing pieces of this one, as long
            # as they fit in the overlap budget and leave room for progress.
            next_first = last + 1
            while (
                next_first - 1 > first
                and tokens(next_first - 1, last) <= self.chunk_overlap
                and tokens(next_first - 1, last + 1) <= self.chunk_size
            ):
                next_first -= 1
            first = next_first
        return groups


def _strip_span(text: str, start: int, end: int) -> Span:
    """Shrink a span so it does not start or end with whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def get_chunking_strategy(settings: Any = None) -> IChunkingStrategy:
    """Build the default strategy from ``CHUNK_SIZE``/``CHUNK_OVERLAP`` settings."""
    if settings is None:
        from backend.core.config import settings as app_settings

        settings = app_settings
    return RecursiveChunkingStrategy(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        token_counter=get_token_counter(settings.CHUNK_TOKEN_ENCODING),
    )
