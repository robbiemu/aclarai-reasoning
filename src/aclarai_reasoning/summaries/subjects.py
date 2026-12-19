"""Compose subject sections using explicit inference and prompt capabilities."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..prompts import _yaml, load_prompt_template

logger = logging.getLogger(__name__)
Context = Mapping[str, Any]
Records = Sequence[Mapping[str, Any]]


def group_clusters(assignments: Mapping[str, int]) -> dict[int, list[str]]:
    """Keep the assignment order both within and between clusters."""
    clusters: dict[int, list[str]] = {}
    for concept, cluster in assignments.items():
        clusters.setdefault(cluster, []).append(concept)
    return clusters


def subject_name(concepts: Sequence[str]) -> str:
    if not concepts:
        return "Untitled Subject"
    if len(concepts) <= 3:
        return " & ".join(concepts)
    return f"{concepts[0]} & Related Topics"


def should_skip(
    concepts: Sequence[str],
    context: Context,
    *,
    min_concepts: int,
    max_concepts: int,
    skip_if_incoherent: bool,
) -> bool:
    if not min_concepts <= len(concepts) <= max_concepts:
        return True
    return skip_if_incoherent and not (
        context.get("shared_claims") or context.get("common_summaries")
    )


def _definition_context(context: Context) -> str:
    parts = []
    for key, title, limit in (
        ("shared_claims", "Shared claims:", 3),
        ("common_summaries", "Common summaries:", 2),
    ):
        if rows := context.get(key):
            parts.append(title)
            parts.extend(f"- {row.get('text', '')}" for row in rows[:limit])
    if web := context.get("web_context"):
        parts.extend(["Web context:", str(web)[:500]])
    return "\n".join(parts) or "No additional context available."


def _blurb_context(context: Context, concept: str) -> str:
    return (
        "\n".join(
            f"- {row.get('text', '')}"
            for key in ("shared_claims", "common_summaries")
            for row in context.get(key) or ()
            if concept in row.get("related_concepts", [])
        )
        or "No specific context available."
    )


def _thread_context(rows: Records, empty: str) -> str:
    return (
        "\n".join(
            f"- {row.get('text', '')} (relates to: {', '.join(row.get('related_concepts', []))})"
            for row in rows
        )
        or empty
    )


@dataclass(frozen=True)
class SubjectSections:
    definition: str
    blurbs: Mapping[str, str]
    threads: str


def template_sections(concepts: Sequence[str], context: Context) -> SubjectSections:
    """Compose the original model-free subject outline."""
    threads = []
    if claims := context.get("shared_claims"):
        threads.append(
            f"- Shared evidence from {len(claims)} claims that span multiple concepts"
        )
    if summaries := context.get("common_summaries"):
        threads.append(f"- Common themes identified in {len(summaries)} summaries")
    if not threads:
        threads.append("- These concepts are grouped based on semantic similarity")
    return SubjectSections(
        f"This subject encompasses {len(concepts)} related concepts that share common themes and relationships.",
        dict.fromkeys(concepts, "related concept in this subject area"),
        "\n".join(threads),
    )


def compose(
    name: str,
    concepts: Sequence[str],
    context: Context,
    *,
    definition: Callable[[str, Sequence[str], Context], str],
    blurb: Callable[[str, str, Context], str],
    threads: Callable[[Records, Records, str | None], str],
) -> SubjectSections:
    """Allow hosts to delegate each section to a separate writer."""
    return SubjectSections(
        definition(name, concepts, context),
        {concept: blurb(concept, name, context) for concept in concepts},
        threads(
            context.get("shared_claims", []),
            context.get("common_summaries", []),
            context.get("web_context"),
        ),
    )


class SubjectWriter:
    """Generate text one section at a time, falling back independently on errors.

    The host provides a synchronous text completion callback and may override
    rendering to apply user template settings. No tools are invoked here.
    """

    def __init__(
        self,
        complete: Callable[[str], str],
        *,
        render: Callable[..., str] | None = None,
    ) -> None:
        self.complete = complete
        if render is None:
            # Missing optional dependencies must not be mistaken for a model failure.
            _yaml()
            render = load_prompt_template
        self.render = render

    def generate_definition(
        self, subject_name: str, concepts: Sequence[str], context: Context
    ) -> str:
        try:
            prompt = self.render(
                "subject_summary_definition",
                subject_name=subject_name,
                concept_list="\n".join(f"- {concept}" for concept in concepts),
                context_info=_definition_context(context),
            )
            return self.complete(prompt).strip()
        except Exception:
            logger.warning("Could not generate a subject definition")
            sample = ", ".join(concepts[:3])
            suffix = "..." if len(concepts) > 3 else ""
            return f"This subject encompasses {len(concepts)} related concepts including {sample}{suffix}."

    def generate_blurb(
        self, concept_name: str, subject_name: str, context: Context
    ) -> str:
        try:
            prompt = self.render(
                "subject_summary_concept_blurb",
                subject_name=subject_name,
                concept_name=concept_name,
                context_info=_blurb_context(context, concept_name),
            )
            return self.complete(prompt).strip()
        except Exception:
            logger.warning("Could not generate a subject concept blurb")
            return f"A key component of {subject_name}"

    def generate_common_threads(
        self,
        shared_claims: Records,
        common_summaries: Records,
        web_context: str | None = None,
    ) -> str:
        try:
            prompt = self.render(
                "subject_summary_common_threads",
                claims_info=_thread_context(
                    shared_claims, "No shared claims available."
                ),
                summaries_info=_thread_context(
                    common_summaries, "No common summaries available."
                ),
                web_context=web_context or "No web context available.",
            )
            return self.complete(prompt).strip()
        except Exception:
            logger.warning("Could not generate common threads")
            return (
                "- This subject brings together multiple related concepts\n"
                "- The concepts share common themes and applications"
            )

    def generate(
        self, name: str, concepts: Sequence[str], context: Context
    ) -> SubjectSections:
        return compose(
            name,
            concepts,
            context,
            definition=self.generate_definition,
            blurb=self.generate_blurb,
            threads=self.generate_common_threads,
        )
