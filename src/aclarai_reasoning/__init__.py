"""Read-only reasoning over bounded, previously resolved evidence."""

from aclarai_contracts import API_VERSION

from .assessment import Comparison, Risk, compare, risks
from .chats import summarize_chats
from .evidence import observation_support, originals
from .synthesis import synthesize

__all__ = [
    "API_VERSION",
    "Comparison",
    "Risk",
    "compare",
    "observation_support",
    "originals",
    "risks",
    "summarize_chats",
    "synthesize",
]
