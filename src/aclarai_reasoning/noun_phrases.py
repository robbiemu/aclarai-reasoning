"""Analyze supplied text using an injected noun-chunk and lemma provider."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Chunk(Protocol):
    text: str


class Token(Protocol):
    is_punct: bool
    is_space: bool
    lemma_: str


class Document(Protocol):
    noun_chunks: Iterable[Chunk]

    def __iter__(self) -> Iterator[Token]: ...


@dataclass
class NounPhraseCandidate:
    """A pending concept candidate and the node from which it was extracted."""

    text: str
    normalized_text: str
    source_node_id: str
    source_node_type: str
    aclarai_id: str
    embedding: list[float] | None = None
    status: str = "pending"
    timestamp: datetime | None = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)


def candidate_id(candidate: NounPhraseCandidate) -> str:
    """Keep the historical document key, including the 50-character prefix."""
    return (
        f"{candidate.source_node_type}_{candidate.source_node_id}_{candidate.text[:50]}"
    )


@dataclass
class ExtractionResult:
    """Public aggregate. A failed node makes this result unsuccessful."""

    candidates: list[NounPhraseCandidate] = field(default_factory=list)
    total_nodes_processed: int = 0
    total_phrases_extracted: int = 0
    successful_extractions: int = 0
    failed_extractions: int = 0
    processing_time: float | None = None
    model_used: str | None = None
    error: str | None = None

    @property
    def is_successful(self) -> bool:
        return self.error is None and self.failed_extractions == 0

    @property
    def success_rate(self) -> float:
        if self.total_nodes_processed == 0:
            return 0.0
        return self.successful_extractions / self.total_nodes_processed


@dataclass
class ExtractionRun:
    """Original extractor API. A run may complete despite individual failures.

    Positional construction and the writable status differ from ExtractionResult.
    """

    is_successful: bool = True
    candidates: list[NounPhraseCandidate] = field(default_factory=list)
    error: str | None = None
    total_nodes_processed: int = 0
    successful_extractions: int = 0
    failed_extractions: int = 0
    total_phrases_extracted: int = 0
    processing_time: float = 0.0
    model_used: str | None = None


class NounPhraseAnalyzer:
    """Extract candidates without fetching nodes or writing to a vector store."""

    def __init__(self, nlp: Callable[[str], Document]):
        self._nlp = nlp

    def _extract_noun_phrases(self, text: str) -> list[str]:
        if not self._nlp:
            return []
        try:
            phrases = (chunk.text.strip() for chunk in self._nlp(text).noun_chunks)
            return [
                phrase for phrase in phrases if len(phrase) > 1 and not phrase.isdigit()
            ]
        except Exception:
            logger.error("Noun chunk extraction failed")
            return []

    def _normalize_phrase(self, phrase: str) -> str:
        if not phrase or not self._nlp:
            return ""
        try:
            normalized = " ".join(
                token.lemma_
                for token in self._nlp(phrase.lower())
                if not token.is_punct and not token.is_space and len(token.lemma_) > 1
            )
        except Exception:
            logger.warning("Lemmatization failed, using lowercase text")
            return re.sub(r"[^\w\s]", "", phrase.lower()).strip()
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", normalized)).strip()

    def extract_node(
        self, text: str, source_node_id: str, source_node_type: str, aclarai_id: str
    ) -> ExtractionRun:
        if not text or not source_node_id:
            return ExtractionRun(
                is_successful=False,
                error=f"Skipping node with missing text or ID: {source_node_id}",
            )
        candidates = []
        for phrase in self._extract_noun_phrases(text):
            normalized = self._normalize_phrase(phrase)
            if len(normalized.strip()) >= 2:
                candidates.append(
                    NounPhraseCandidate(
                        phrase, normalized, source_node_id, source_node_type, aclarai_id
                    )
                )
        return ExtractionRun(candidates=candidates)

    # Existing integrations call or override this method directly.
    _extract_from_node = extract_node

    def extract_nodes(self, nodes: Iterable[Mapping[str, Any]]) -> ExtractionRun:
        result = ExtractionRun()
        for node in nodes:
            result.total_nodes_processed += 1
            try:
                item = self._extract_from_node(
                    text=node.get("text", ""),
                    source_node_id=node.get("id", ""),
                    source_node_type=node.get("node_type", ""),
                    aclarai_id=node.get("id", ""),
                )
                if item.is_successful:
                    result.candidates.extend(item.candidates)
                    result.successful_extractions += 1
                else:
                    result.failed_extractions += 1
            except Exception:
                result.failed_extractions += 1
                logger.warning("Noun phrase extraction failed for one node")
        result.total_phrases_extracted = len(result.candidates)
        return result
