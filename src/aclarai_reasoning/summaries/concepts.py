"""Build concept prompts and example sections from already retrieved context."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

CLAIM_INSTRUCTIONS = (
    "You are an expert in retrieving claims related to a specific concept from a knowledge graph. "
    "Use the available tools to find and return a list of claims."
)
RELATED_INSTRUCTIONS = (
    "You are an expert in finding semantically similar concepts using a vector store. "
    "Use the available tools to find and return a list of related concepts."
)


def retrieval_questions(concept_text: str) -> tuple[str, str]:
    return (
        f'Find all claims related to the concept: "{concept_text}"',
        f'Find concepts semantically similar to: "{concept_text}"',
    )


def parse_response(response: str | list[str] | None) -> list[str]:
    if isinstance(response, str):
        return [
            line.strip().lstrip("- *") for line in response.split("\n") if line.strip()
        ]
    return response if isinstance(response, list) else []


def should_skip(context: Mapping[str, Any], *, skip_if_no_claims: bool) -> bool:
    return skip_if_no_claims and not context.get("claims")


def concept_prompt(
    concept_text: str, context: Mapping[str, Any], *, concept_id: str, version: int
) -> str:
    parts = [
        f"Generate a comprehensive concept page for the concept: {concept_text}",
        "",
        "The page should follow this format:",
        f"## Concept: {concept_text}",
        "",
        "[A clear, informative definition of what this concept represents]",
        "",
        "### Examples",
        "[Relevant examples with proper anchor references]",
        "",
        "### See Also",
        "[Related concepts as Obsidian-style wiki links]",
        "",
        "Context information available:",
    ]
    if claims := context.get("claims"):
        parts.append(
            f"\nClaims that support or mention this concept ({len(claims)} total):"
        )
        parts.extend(f"- {claim}" for claim in claims[:5])
    if summaries := context.get("summaries"):
        parts.append(f"\nSummaries that mention this concept ({len(summaries)} total):")
        parts.extend(f"- {summary['text']}" for summary in summaries[:3])
    if related := context.get("related_concepts"):
        parts.append(f"\nRelated concepts found: {', '.join(related)}")
    if utterances := context.get("related_utterances"):
        parts.append(f"\nRelated utterances ({len(utterances)} total):")
        parts.extend(f"- {utterance['text']}" for utterance in utterances)
    parts.extend(
        [
            "",
            "Requirements:",
            "1. Write a clear, informative definition that synthesizes the available context",
            "2. Include up to 5 relevant examples from the claims and summaries, each with a proper ^anchor_id reference",
            "3. Include related concepts as [[wiki-style links]] in the See Also section",
            "4. Use professional, encyclopedia-style language",
            "5. Be comprehensive but concise",
            f"6. End with the metadata: <!-- aclarai:id={concept_id} ver={version} --> and ^{concept_id}",
            "",
            "Generate the complete concept page now:",
        ]
    )
    return "\n".join(parts)


def generate_concept(
    concept_text: str,
    context: Mapping[str, Any],
    *,
    concept_id: str,
    version: int,
    complete: Callable[[str], str],
) -> str:
    prompt = concept_prompt(
        concept_text, context, concept_id=concept_id, version=version
    )
    return str(complete(prompt)).strip()


@dataclass(frozen=True)
class ConceptSections:
    definition: str
    # None means examples were withheld by the limit. () means none were found.
    examples: tuple[tuple[str, str | None], ...] | None
    related_concepts: tuple[str, ...] | None


def concept_sections(
    concept_text: str,
    context: Mapping[str, Any],
    *,
    max_examples: int = 5,
    include_see_also: bool = True,
) -> ConceptSections:
    """Choose claims first and summaries second, limiting each source independently."""
    examples: list[tuple[str, str | None]] = []
    for key, kind in (("claims", "claim"), ("summaries", "summary")):
        for item in (context.get(key) or ())[:max_examples]:
            if isinstance(item, dict) and "text" in item and "aclarai_id" in item:
                examples.append((item["text"], item["aclarai_id"]))
            else:
                examples.append(
                    (f"{item} # Fallback for unexpected {kind} format", None)
                )
    withheld = not examples and (context.get("claims") or context.get("summaries"))
    return ConceptSections(
        f"This concept represents: {concept_text}",
        None if withheld else tuple(examples),
        tuple(context.get("related_concepts") or ()) if include_see_also else None,
    )
