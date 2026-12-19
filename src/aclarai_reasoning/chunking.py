"""Coherence rules and source metadata for utterances split by the caller."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass
class ChunkMetadata:
    """One numbered segment and the original utterance it came from."""

    aclarai_block_id: str
    chunk_index: int
    original_text: str
    text: str
    token_count: int | None = None
    offset_start: int | None = None
    offset_end: int | None = None


def count_tokens(text: str) -> int:
    """Legacy word-count approximation for short prefixes."""
    return len(text.split())


def merge_prefixes(
    chunks: Sequence[T],
    *,
    text: Callable[[T], str],
    merge: Callable[[T, str], T],
    merge_colon_endings: bool,
    merge_short_prefixes: bool,
    min_chunk_tokens: int,
) -> list[T]:
    """Combine at most one following chunk, retaining the first chunk's metadata."""
    output = []
    index = 0
    while index < len(chunks):
        current = chunks[index]
        index += 1
        if index < len(chunks):
            left, right = text(current).strip(), text(chunks[index]).strip()
            continuation = right and (
                right[0].islower() or right.startswith(("`", '"', "'"))
            )
            if (merge_colon_endings and left.endswith(":") and continuation) or (
                merge_short_prefixes and count_tokens(left) < min_chunk_tokens
            ):
                current = merge(current, f"{left} {right}")
                index += 1
        output.append(current)
    return output


def numbered_chunks(
    block_id: str, original_text: str, segments: Iterable[str]
) -> list[ChunkMetadata]:
    return [
        ChunkMetadata(block_id, index, original_text, segment)
        for index, segment in enumerate(segments)
    ]
