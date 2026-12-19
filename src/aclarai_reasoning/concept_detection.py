"""Legacy concept recommendations from supplied nearest-neighbor evidence.

Recommendations do not establish support for a claim or authorize a write.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .noun_phrases import NounPhraseCandidate, candidate_id


class ConceptAction(Enum):
    """Actions that can be taken for a concept candidate."""

    MERGED = "merged"  # Candidate is similar to existing concept
    PROMOTED = "promoted"  # Candidate should become a new canonical concept


@dataclass
class SimilarityMatch:
    """
    Represents a similarity match between a candidate and existing concept.
    """

    candidate_id: str  # ID of the concept candidate
    matched_concept_id: str | None  # ID of the matched canonical concept (if any)
    matched_candidate_id: str | None  # ID of matched candidate (if any)
    similarity_score: float  # Cosine similarity score
    matched_text: str  # Text of the matched item
    metadata: dict[str, Any] = field(default_factory=dict)  # Additional metadata


@dataclass
class ConceptDetectionResult:
    """
    Result of concept detection for a single candidate.
    Contains the recommended action and any similarity matches found.
    """

    candidate_id: str
    candidate_text: str
    action: ConceptAction
    similarity_matches: list[SimilarityMatch] = field(default_factory=list)
    confidence: float = 1.0  # Confidence in the decision
    reason: str = ""  # Human-readable explanation of the decision

    @property
    def best_match(self) -> SimilarityMatch | None:
        """Get the best similarity match if any."""
        if not self.similarity_matches:
            return None
        return max(self.similarity_matches, key=lambda m: m.similarity_score)


@dataclass
class ConceptDetectionBatch:
    """
    Result of processing a batch of concept candidates.
    """

    results: list[ConceptDetectionResult] = field(default_factory=list)
    total_processed: int = 0
    merged_count: int = 0
    promoted_count: int = 0
    processing_time: float | None = None
    error: str | None = None

    @property
    def is_successful(self) -> bool:
        """Check if the batch processing was successful."""
        return self.error is None

    @property
    def merge_rate(self) -> float:
        """Calculate the rate of candidates that were merged."""
        if self.total_processed == 0:
            return 0.0
        return self.merged_count / self.total_processed

    @property
    def promotion_rate(self) -> float:
        """Calculate the rate of candidates that were promoted."""
        if self.total_processed == 0:
            return 0.0
        return self.promoted_count / self.total_processed


def similarity_matches(
    candidate: NounPhraseCandidate,
    neighbors: Iterable[tuple[int, float]],
    metadata: Mapping[int, dict[str, Any]],
) -> list[SimilarityMatch]:
    """Project ranked neighbors, ignoring missing labels and normalized self-hits."""
    matches = []
    for label, score in neighbors:
        row = metadata.get(int(label))
        if row is None or row.get("normalized_text") == candidate.normalized_text:
            continue
        matches.append(
            SimilarityMatch(
                candidate_id=candidate_id(candidate),
                matched_candidate_id=row.get("id"),
                matched_concept_id=None,
                similarity_score=float(score),
                matched_text=row.get("normalized_text", ""),
                metadata=row,
            )
        )
    return matches


def detect_action(
    candidate: NounPhraseCandidate,
    matches: list[SimilarityMatch],
    threshold: float,
) -> ConceptDetectionResult:
    """Recommend a merge only when the strongest match meets the cutoff."""
    result = ConceptDetectionResult(
        candidate_id=candidate_id(candidate),
        candidate_text=candidate.text,
        action=ConceptAction.PROMOTED,
        similarity_matches=matches,
    )
    best = result.best_match
    if best is None:
        result.reason = "No similar candidates found, promoting as new concept"
    elif best.similarity_score >= threshold:
        result.action = ConceptAction.MERGED
        result.confidence = min(best.similarity_score, 1.0)
        result.reason = (
            f"Found similar candidate '{best.matched_text}' with similarity "
            f"{best.similarity_score:.3f} >= {threshold}"
        )
    else:
        result.confidence = 1.0 - best.similarity_score
        result.reason = (
            f"Best similarity {best.similarity_score:.3f} < {threshold}, "
            "promoting as new concept"
        )
    return result


def process_batch(
    candidates: Sequence[NounPhraseCandidate],
    *,
    detect: Callable[[NounPhraseCandidate], ConceptDetectionResult],
    prepare: Callable[[], Any] | None = None,
) -> ConceptDetectionBatch:
    """Keep input order and report a batch error when the index is unavailable."""
    started = time.monotonic()
    batch = ConceptDetectionBatch(total_processed=len(candidates))
    try:
        if prepare is not None:
            prepare()
        batch.results = [detect(candidate) for candidate in candidates]
        batch.merged_count = sum(
            r.action == ConceptAction.MERGED for r in batch.results
        )
        batch.promoted_count = sum(
            r.action == ConceptAction.PROMOTED for r in batch.results
        )
    except Exception as exc:
        batch.error = str(exc)
    batch.processing_time = time.monotonic() - started
    return batch
