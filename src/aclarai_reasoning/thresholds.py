"""Quality policies for previously evaluated claims."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def compute_geometric_mean(
    entailed_score: float | None,
    coverage_score: float | None,
    decontextualization_score: float | None,
    *,
    log: logging.Logger = logger,
) -> float | None:
    """Return a three-score geometric mean, withholding incomplete or invalid scores."""
    if (
        entailed_score is None
        or coverage_score is None
        or decontextualization_score is None
    ):
        log.debug("Cannot compute geometric mean: null scores present")
        return None
    for name, score in (
        ("entailed_score", entailed_score),
        ("coverage_score", coverage_score),
        ("decontextualization_score", decontextualization_score),
    ):
        if not 0.0 <= score <= 1.0:
            log.warning("Score %s=%s is outside valid range [0.0, 1.0]", name, score)
            return None
    mean = (entailed_score * coverage_score * decontextualization_score) ** (1 / 3)
    log.debug("Computed geometric mean: %.3f", mean)
    return mean


def meets_quality_threshold(
    entailed_score: float | None,
    coverage_score: float | None,
    decontextualization_score: float | None,
    quality_threshold: float,
) -> bool:
    mean = compute_geometric_mean(
        entailed_score, coverage_score, decontextualization_score
    )
    return mean is not None and mean >= quality_threshold


def should_allow_concept_linking(
    entailed_score: float | None,
    coverage_score: float | None,
    decontextualization_score: float | None,
    quality_threshold: float,
    relationship_type: str = "SUPPORTS_CONCEPT",
) -> bool:
    """Mentions only require complete scores. All other links require quality."""
    if relationship_type == "MENTIONS_CONCEPT":
        return None not in (entailed_score, coverage_score, decontextualization_score)
    return meets_quality_threshold(
        entailed_score, coverage_score, decontextualization_score, quality_threshold
    )


should_allow_vault_promotion = meets_quality_threshold
should_include_in_summaries = meets_quality_threshold
