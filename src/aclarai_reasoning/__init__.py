"""Read-only reasoning over bounded, previously resolved evidence."""

from aclarai_contracts import API_VERSION

from .assessment import Comparison, Risk, compare, risks
from .chats import summarize_chats
from .drafts import write_chats
from .evidence import observation_support, originals
from .library import synthesize_chats
from .population import correction_support
from .references import consolidate_references
from .synthesis import (
    BatchAnalysis,
    analyze_batch,
    finish_batches,
    model_prompt,
    prior_omission_checkpoint,
    requires_correction,
    synthesize,
)

__all__ = [
    "API_VERSION",
    "BatchAnalysis",
    "Comparison",
    "Risk",
    "analyze_batch",
    "compare",
    "consolidate_references",
    "correction_support",
    "finish_batches",
    "model_prompt",
    "observation_support",
    "originals",
    "prior_omission_checkpoint",
    "requires_correction",
    "risks",
    "summarize_chats",
    "synthesize",
    "synthesize_chats",
    "write_chats",
]
