"""Unit tests for backend.infrastructure.text_chunking."""

import re

import pytest
from pydantic import ValidationError

from backend.core.config import Settings
from backend.infrastructure.text_chunking import (
    ApproximateTokenCounter,
    Chunk,
    IChunkingStrategy,
    RecursiveChunkingStrategy,
    get_chunking_strategy,
    get_token_counter,
)

COUNTER = ApproximateTokenCounter()


def make_sentences(n: int) -> list[str]:
    return [
        f"Sentence number {i} explains topic {i % 7} in a few plain words."
        for i in range(n)
    ]


def strategy(size: int, overlap: int) -> RecursiveChunkingStrategy:
    return RecursiveChunkingStrategy(
        chunk_size=size, chunk_overlap=overlap, token_counter=COUNTER
    )


def assert_valid_chunks(text: str, chunks: list[Chunk], size: int) -> None:
    assert chunks, "expected at least one chunk"
    for i, c in enumerate(chunks):
        assert c.chunk_index == i
        assert c.content == text[c.start_char : c.end_char]
        assert c.content == c.content.strip()
        assert 1 <= c.token_count <= size
        assert c.token_count == COUNTER.count(c.content)
    # Ordered, progressing, and covering all non-whitespace text.
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char > prev.start_char
        assert cur.end_char > prev.end_char
        assert text[prev.end_char : cur.start_char].strip() == ""
    assert text[: chunks[0].start_char].strip() == ""
    assert text[chunks[-1].end_char :].strip() == ""


def test_is_a_chunking_strategy():
    assert isinstance(strategy(50, 10), IChunkingStrategy)


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t"])
def test_empty_text_returns_no_chunks(text):
    assert strategy(50, 10).chunk(text) == []


def test_short_text_is_a_single_chunk_with_metadata():
    text = "  Photosynthesis converts light into chemical energy.  "
    meta = {"document_id": "doc-1", "source": "notes"}
    chunks = strategy(50, 10).chunk(text, meta)

    assert len(chunks) == 1
    assert chunks[0].content == text.strip()
    assert chunks[0].metadata == meta
    assert chunks[0].metadata is not meta  # copied, not shared
    assert len(chunks[0].content_hash) == 64


def test_long_text_respects_size_and_preserves_sentences():
    sentences = make_sentences(40)
    text = " ".join(sentences)
    size, overlap = 60, 20
    chunks = strategy(size, overlap).chunk(text)

    assert len(chunks) > 1
    assert_valid_chunks(text, chunks, size)
    sentence_set = set(sentences)
    for c in chunks:
        parts = re.split(r"(?<=\.)\s+", c.content)
        assert all(p in sentence_set for p in parts), c.content


def test_consecutive_chunks_overlap_within_budget():
    text = " ".join(make_sentences(40))
    size, overlap = 60, 20
    chunks = strategy(size, overlap).chunk(text)

    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char < prev.end_char, "expected overlapping chunks"
        shared = text[cur.start_char : prev.end_char]
        assert 0 < COUNTER.count(shared) <= overlap


def test_zero_overlap_produces_disjoint_chunks():
    text = " ".join(make_sentences(30))
    chunks = strategy(40, 0).chunk(text)

    assert_valid_chunks(text, chunks, 40)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char >= prev.end_char


def test_paragraph_boundaries_are_preferred():
    para_a = " ".join(make_sentences(3))
    para_b = " ".join(make_sentences(3)[::-1])
    text = f"{para_a}\n\n{para_b}"
    size = COUNTER.count(para_a) + 2  # fits one paragraph, not both
    chunks = strategy(size, 0).chunk(text)

    assert [c.content for c in chunks] == [para_a, para_b]


def test_abbreviation_is_not_a_sentence_break():
    text = "Use vectors, e.g. arrows in space. Then add them."
    # 11 approximate tokens for the first sentence, 15 for the whole text.
    chunks = strategy(12, 0).chunk(text)
    assert [c.content for c in chunks] == [
        "Use vectors, e.g. arrows in space.",
        "Then add them.",
    ]


def test_oversized_sentence_and_word_are_hard_split():
    long_sentence = " ".join(f"word{i}" for i in range(100)) + "."
    long_word = "x" * 500
    text = f"{long_sentence}\n\n{long_word}"
    counter = get_token_counter()
    chunker = RecursiveChunkingStrategy(
        chunk_size=20, chunk_overlap=5, token_counter=counter
    )
    chunks = chunker.chunk(text)

    assert len(chunks) > 2
    for c in chunks:
        assert c.content == text[c.start_char : c.end_char]
        assert 1 <= c.token_count <= 20
    for prev, cur in zip(chunks, chunks[1:]):
        assert text[prev.end_char : cur.start_char].strip() == ""
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)


@pytest.mark.parametrize(
    "size,overlap", [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 150)]
)
def test_invalid_parameters_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        RecursiveChunkingStrategy(
            chunk_size=size, chunk_overlap=overlap, token_counter=COUNTER
        )


def test_settings_defaults_and_bounds():
    s = Settings(_env_file=None)
    assert s.CHUNK_SIZE == 800
    assert s.CHUNK_OVERLAP == 150
    with pytest.raises(ValidationError):
        Settings(_env_file=None, CHUNK_SIZE=1200)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, CHUNK_OVERLAP=50)


def test_factory_uses_settings():
    s = Settings(_env_file=None, CHUNK_SIZE=600, CHUNK_OVERLAP=120)
    chunker = get_chunking_strategy(s)
    assert isinstance(chunker, RecursiveChunkingStrategy)
    assert (chunker.chunk_size, chunker.chunk_overlap) == (600, 120)

    text = "\n\n".join(" ".join(make_sentences(20)) for _ in range(10))
    chunks = chunker.chunk(text)
    assert len(chunks) > 1
    assert all(c.token_count <= 600 for c in chunks)


# --------------------------------------------------------------------------- #
# Task 6.5: size/overlap at configured ranges and sentence boundaries
# --------------------------------------------------------------------------- #

import random

VOCAB = (
    "cell energy light plant water carbon atom force mass speed graph node "
    "equation value theory model system field wave charge reaction acid"
).split()


def random_document(seed: int, max_sentence_words: int) -> tuple[str, set[int], set[int]]:
    """Build a text of paragraphs of sentences ending in '.', '!' or '?'.

    Returns the text and the sets of sentence start and end offsets.
    """
    rng = random.Random(seed)
    starts: set[int] = set()
    ends: set[int] = set()
    text = ""
    for p in range(rng.randint(1, 6)):
        if p:
            text += "\n\n"
        for s in range(rng.randint(1, 12)):
            if s:
                text += " "
            words = [rng.choice(VOCAB) for _ in range(rng.randint(2, max_sentence_words))]
            words[0] = words[0].capitalize()
            sentence = " ".join(words) + rng.choice(".!?")
            starts.add(len(text))
            text += sentence
            ends.add(len(text))
    return text, starts, ends


def assert_overlap_within_budget(text: str, chunks: list[Chunk], overlap: int) -> None:
    for prev, cur in zip(chunks, chunks[1:]):
        if cur.start_char < prev.end_char:
            shared = text[cur.start_char : prev.end_char]
            assert COUNTER.count(shared) <= overlap


@pytest.mark.parametrize("size,overlap", [(500, 100), (800, 150), (1000, 200)])
def test_configured_ranges_respect_size_and_overlap(size, overlap):
    """Req 1.2: chunks of 500-1000 tokens with 100-200 tokens of overlap."""
    sentences = make_sentences(500)
    text = " ".join(sentences)
    chunks = strategy(size, overlap).chunk(text)

    assert len(chunks) > 2
    assert_valid_chunks(text, chunks, size)
    for prev, cur in zip(chunks, chunks[1:]):
        shared = text[cur.start_char : prev.end_char]
        # Sentences are ~12 tokens, so the overlap budget is nearly filled.
        assert overlap - 15 < COUNTER.count(shared) <= overlap
    # Every chunk except the last is close to full.
    assert all(c.token_count > size - 15 for c in chunks[:-1])


N_RANDOM_CASES = 10  # seeded random documents for the invariant test


@pytest.mark.parametrize("seed", range(N_RANDOM_CASES))
def test_random_documents_keep_invariants_and_sentence_boundaries(seed):
    """Seeded random texts: size, overlap, coverage and sentence alignment."""
    rng = random.Random(1000 + seed)
    size = rng.randint(20, 80)
    overlap = rng.randint(0, size // 2)
    # Each sentence fits in a chunk, so no sentence should ever be split.
    text, starts, ends = random_document(seed, max_sentence_words=size - 2)
    chunks = strategy(size, overlap).chunk(text, {"seed": seed})

    assert_valid_chunks(text, chunks, size)
    assert_overlap_within_budget(text, chunks, overlap)
    for c in chunks:
        assert c.start_char in starts, (seed, c.content)
        assert c.end_char in ends, (seed, c.content)
        assert c.metadata == {"seed": seed}


def test_overlap_region_is_whole_sentences():
    sentences = [f"Fact {i} is about cells and energy!" for i in range(30)]
    text = " ".join(sentences)
    chunks = strategy(30, 10).chunk(text)

    assert len(chunks) > 1
    for prev, cur in zip(chunks, chunks[1:]):
        shared = text[cur.start_char : prev.end_char]
        parts = re.split(r"(?<=!)\s+", shared)
        assert parts and all(p in sentences for p in parts), shared


def test_chunk_metadata_is_independent_per_chunk():
    chunks = strategy(30, 5).chunk(" ".join(make_sentences(20)), {"doc": "d1"})
    chunks[0].metadata["doc"] = "changed"
    assert all(c.metadata == {"doc": "d1"} for c in chunks[1:])
