"""Legacy embedding batches and consistency checks using supplied capabilities."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .chunking import ChunkMetadata
from .noun_phrases import NounPhraseCandidate

EmbedBatch = Callable[[list[str]], list[list[float]]]


@dataclass
class EmbeddedChunk:
    chunk_metadata: ChunkMetadata
    embedding: list[float]
    model_name: str
    embedding_dim: int


def embed_texts(
    texts: Sequence[str], *, embed: Callable[[str], list[float]], batch_size: int
) -> list[list[float]]:
    """Preserve the legacy single-text capability and input order within batches."""
    if batch_size <= 0:
        raise ValueError("Embedding batch size must be positive")
    embeddings = []
    for start in range(0, len(texts), batch_size):
        embeddings.extend(embed(text) for text in texts[start : start + batch_size])
    return embeddings


def embed_chunks(
    chunks: Sequence[ChunkMetadata], *, model_name: str, embed_batch: EmbedBatch
) -> list[EmbeddedChunk]:
    if not chunks:
        return []
    if not model_name:
        raise ValueError("Model name must be specified in configuration")
    vectors = embed_batch([chunk.text for chunk in chunks])
    return [
        EmbeddedChunk(chunk, vector, model_name, len(vector))
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def fill_candidate_embeddings(
    candidates: Sequence[NounPhraseCandidate], *, embed_batch: EmbedBatch
) -> None:
    """Embed only missing vectors and preserve existing vectors and provenance."""
    missing = [candidate for candidate in candidates if candidate.embedding is None]
    if not missing:
        return
    vectors = embed_batch([candidate.normalized_text for candidate in missing])
    if len(vectors) != len(missing):
        raise ValueError("Expected one embedding for each missing candidate")
    for candidate, vector in zip(missing, vectors, strict=True):
        candidate.embedding = vector


def validate_embeddings(
    embedded_chunks: Sequence[EmbeddedChunk], *, model_name: str, expected_dim: int
) -> dict[str, Any]:
    """Return the legacy validation report, including configuration mismatches."""
    if not embedded_chunks:
        return {"status": "error", "message": "No embedded chunks to validate"}
    dimensions = [chunk.embedding_dim for chunk in embedded_chunks]
    consistent = len(set(dimensions)) == 1
    invalid = sum(
        any(
            not isinstance(x, (int, float)) or not math.isfinite(x)
            for x in chunk.embedding
        )
        for chunk in embedded_chunks
    )
    return {
        "status": "warning" if invalid or not consistent else "success",
        "total_chunks": len(embedded_chunks),
        "model_name": model_name,
        "expected_dimension": expected_dim,
        "actual_dimensions": {
            "min": min(dimensions),
            "max": max(dimensions),
            "unique": list(set(dimensions)),
        },
        "dimension_consistent": consistent,
        "dimension_matches_config": all(dim == expected_dim for dim in dimensions),
        "invalid_embeddings": invalid,
        "all_embeddings_valid": invalid == 0,
    }


def matches_filter(
    metadata: Mapping[str, Any], filter_metadata: Mapping[str, Any] | None
) -> bool:
    return filter_metadata is None or all(
        metadata.get(key) == value for key, value in filter_metadata.items()
    )


def filter_hits(
    hits: Iterable[tuple[dict[str, Any], float]],
    *,
    threshold: float | None,
    metadata: Mapping[str, Any] | None = None,
) -> list[tuple[dict[str, Any], float]]:
    """Apply the same inclusive threshold to utterance and candidate searches."""
    return [
        (row, score)
        for row, score in hits
        if (threshold is None or score >= threshold) and matches_filter(row, metadata)
    ]
