"""Read-only classification and selection rules for legacy claim links."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypedDict, TypeVar

from .thresholds import should_allow_concept_linking

T = TypeVar("T")
_RELATIONS = ("SUPPORTS_CONCEPT", "MENTIONS_CONCEPT", "CONTRADICTS_CONCEPT")


class Classification(TypedDict):
    relation: str
    strength: float
    entailed_score: float | None
    coverage_score: float | None


def classification_prompt(
    claim_text: str,
    concept_text: str,
    *,
    source_sentence: str | None = None,
    summary_block: str | None = None,
) -> str:
    """Create the original classifier prompt, including any supplied context."""
    # Base prompt structure from the architecture document
    prompt_lines = [
        "You are a semantic classifier tasked with identifying the relationship between a claim and a concept.",
        "",
        "Claim:",
        f'"{claim_text}"',
        "",
        "Concept:",
        f'"{concept_text}"',
    ]
    # Add context if available
    if source_sentence or summary_block:
        prompt_lines.extend(["", "Context (optional):"])
        if source_sentence:
            prompt_lines.append(f'- Source sentence: "{source_sentence}"')
        if summary_block:
            prompt_lines.append(f'- Summary block: "{summary_block}"')
    # Add instructions
    prompt_lines.extend(
        [
            "",
            "Instructions:",
            "1. Classify the relationship:",
            "   - SUPPORTS_CONCEPT: The claim directly supports or affirms the concept.",
            "   - MENTIONS_CONCEPT: The claim is related to the concept but does not affirm or refute it.",
            "   - CONTRADICTS_CONCEPT: The claim contradicts the concept.",
            "",
            "2. Rate the strength of the relationship (0.0 to 1.0), where 1.0 is strong and direct.",
            "3. Estimate whether the claim is entailed by its context (entailed_score).",
            "4. Estimate how completely the claim covers the verifiable content of its context (coverage_score).",
            "",
            "Output as JSON:",
            "{",
            '  "relation": "SUPPORTS_CONCEPT",',
            '  "strength": 0.92,',
            '  "entailed_score": 0.98,',
            '  "coverage_score": 0.87',
            "}",
        ]
    )
    return "\n".join(prompt_lines)


def _unit_score(value: Any) -> float:
    score = float(value)
    if isinstance(value, bool) or not math.isfinite(score):
        raise ValueError("Expected a finite numeric score")
    return min(1.0, max(0.0, score))


def parse_classification(response_text: str) -> Classification | None:
    """Accept JSON embedded in prose, retaining the legacy finite score clamps."""
    if not isinstance(response_text, str):
        return None
    start, end = response_text.find("{"), response_text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(response_text[start : end + 1])
        relation = data["relation"]
        if relation not in _RELATIONS:
            return None
        return Classification(
            relation=relation,
            strength=_unit_score(data["strength"]),
            entailed_score=_unit_score(data["entailed_score"])
            if data.get("entailed_score") is not None
            else None,
            coverage_score=_unit_score(data["coverage_score"])
            if data.get("coverage_score") is not None
            else None,
        )
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def select_candidates(
    nodes: Iterable[tuple[str, Mapping[str, Any]]],
    scores: Iterable[float],
    threshold: float,
    *,
    candidate: Callable[..., T],
) -> list[T]:
    """Keep the ranking and provenance of scored nodes meeting the cutoff."""
    return [
        candidate(
            metadata.get("concept_id", node_id),
            metadata.get("normalized_text", metadata.get("text")),
            score,
            metadata.get("source_node_id"),
            metadata.get("source_node_type"),
            metadata.get("aclarai_id"),
        )
        for (node_id, metadata), score in zip(nodes, scores, strict=False)
        if score >= threshold
    ]


def eligible_link(
    relation: str,
    strength: float,
    claim: Mapping[str, Any],
    *,
    min_strength: float,
    min_quality: float,
) -> bool:
    """Use the claim's own evaluations, never the classifier's estimates."""
    return (
        min_strength <= strength <= 1
        and relation in _RELATIONS
        and should_allow_concept_linking(
            claim.get("entailed_score"),
            claim.get("coverage_score"),
            claim.get("decontextualization_score"),
            min_quality,
            relation,
        )
    )
