"""Group supplied claim and sentence records and summarize them in memory."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..thresholds import compute_geometric_mean

logger = logging.getLogger(__name__)
Record = dict[str, Any]


@dataclass
class SummaryInput:
    """A group of claims and sentences linked to their source blocks."""

    claims: list[Record] = field(default_factory=list)
    sentences: list[Record] = field(default_factory=list)
    group_context: str | None = None

    @property
    def all_texts(self) -> list[str]:
        return [
            text
            for row in (*self.claims, *self.sentences)
            if (text := row.get("text", "")).strip()
        ]

    @property
    def source_block_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                row["source_block_id"]
                for row in (*self.claims, *self.sentences)
                if "source_block_id" in row
            )
        )


def seed_claims(claims: Iterable[Record], quality_threshold: float) -> list[Record]:
    """Use at most the 50 strongest eligible seeds, preserving order on ties."""
    eligible = []
    for claim in claims:
        quality = compute_geometric_mean(
            claim.get("entailed_score"),
            claim.get("coverage_score"),
            claim.get("decontextualization_score"),
        )
        if quality is not None and quality >= quality_threshold:
            eligible.append((quality, claim))
    eligible.sort(key=lambda item: item[0], reverse=True)
    return [claim for _, claim in eligible[:50]]


def neighborhoods(
    seeds: Sequence[Record],
    *,
    search: Callable[[str], Iterable[str]],
    resolve: Callable[[list[str]], tuple[list[Record], list[Record]]],
    max_groups: int = 10,
    min_group_size: int = 2,
) -> list[SummaryInput]:
    """Resolve disjoint neighborhoods in seed order.

    The host chooses search bounds and threshold. The legacy algorithm consumes
    each distinct block on its first appearance, even in a small neighborhood.
    A failed lookup leaves later seeds eligible.
    """
    groups = []
    seen: set[str] = set()
    for seed in seeds[:max_groups]:
        if len(groups) >= max_groups:
            break
        text = seed.get("source_block_text") or seed.get("text")
        if not text or seed.get("source_block_id") in seen:
            continue
        try:
            ids = []
            for block_id in search(text):
                if block_id and block_id not in seen:
                    ids.append(block_id)
                    seen.add(block_id)
            if len(ids) < min_group_size:
                continue
            claims, sentences = resolve(ids)
            if claims or sentences:
                groups.append(
                    SummaryInput(
                        claims,
                        sentences,
                        f"Semantic neighborhood for: {seed.get('text', '')[:50]}...",
                    )
                )
        except Exception:
            logger.warning("Could not resolve a summary neighborhood")
    return groups


def linked_concepts(links: Mapping[str, Sequence[Record]]) -> list[str]:
    """Select the three strongest links per claim and deduplicate in first-seen order."""
    names: dict[str, None] = {}
    for concepts in links.values():
        ranked = sorted(
            concepts, key=lambda item: item.get("strength", 0.0), reverse=True
        )
        for concept in ranked[:3]:
            if name := concept.get("concept_text", "").strip():
                names[name] = None
    return list(names)


def summary_prompt(summary_input: SummaryInput) -> str:
    return "\n".join(
        [
            "You are a specialized summarization agent for a knowledge management system.",
            "Your task is to create concise, informative summaries of related claims and statements.",
            "",
            "Please summarize the following content into coherent bullet points:",
            "- Focus on the key claims and factual statements",
            "- Group related concepts together",
            "- Keep each point concise but informative",
            "- Maintain the original meaning and context",
            "",
            "Content to summarize:",
            *(f"{i}. {text}" for i, text in enumerate(summary_input.all_texts, 1)),
            "",
            "Summary (as bullet points):",
        ]
    )


def summarize(
    summary_input: SummaryInput,
    complete: Callable[[str], str],
    *,
    prompt: Callable[[SummaryInput], str] = summary_prompt,
) -> str:
    """Call the supplied model only when at least one text is present."""
    if not summary_input.all_texts:
        raise ValueError("No content to summarize")
    return complete(prompt(summary_input)).strip()
