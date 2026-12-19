"""Read-only reasoning over bounded, previously resolved evidence."""

from aclarai_contracts import API_VERSION

from .assessment import Comparison, Risk, compare, risks
from .evidence import originals
from .synthesis import synthesize

__all__ = [
    "API_VERSION",
    "Comparison",
    "Risk",
    "compare",
    "originals",
    "risks",
    "synthesize",
]
