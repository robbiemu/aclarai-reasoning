"""Group ordered concept embeddings, independently of graph and vector storage.

Only the matrix adapter needs NumPy. A caller can inject an estimator factory
or install the clustering extra for the default scikit-learn implementations.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


class ClusterAssignment:
    """Concept groups numbered by first appearance, with outliers kept separate."""

    def __init__(self):
        self.concept_to_cluster: dict[str, int] = {}
        self.cluster_to_concepts: dict[int, list[str]] = {}
        self.outliers: set[str] = set()
        self.cluster_counter = 0

    def add_cluster(self, concept_ids: list[str]) -> int:
        cluster_id = self.cluster_counter
        self.cluster_counter += 1
        self.cluster_to_concepts[cluster_id] = concept_ids
        for concept_id in concept_ids:
            self.concept_to_cluster[concept_id] = cluster_id
        return cluster_id

    def add_outlier(self, concept_id: str) -> None:
        self.outliers.add(concept_id)

    def get_cluster_assignments(self) -> dict[str, int]:
        return self.concept_to_cluster.copy()

    def get_clusters(self) -> dict[int, list[str]]:
        return self.cluster_to_concepts.copy()


def embedding_matrix(
    names: Sequence[str], vectors: Mapping[str, Sequence[float]]
) -> tuple[np.ndarray, list[str]]:
    """Align a sparse, unordered bulk lookup to the original concept order."""
    import numpy as np

    found = [name for name in names if name in vectors]
    if not found:
        return np.array([]), []
    return np.array([vectors[name] for name in found], dtype=np.float32), found


class Estimator(Protocol):
    def fit_predict(self, embeddings: object) -> Iterable[int]: ...


def cluster_concepts(
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    concept_names: Sequence[str],
    *,
    algorithm: str,
    similarity_threshold: float,
    min_concepts: int,
    max_concepts: int,
    estimator_factory: Callable[..., Estimator] | None = None,
) -> ClusterAssignment:
    """Fit a cosine-distance model and preserve legacy size and outlier handling."""
    result = ClusterAssignment()
    size = len(embeddings)
    if size == 0:
        return result
    if algorithm.lower() == "dbscan":
        if estimator_factory is None:
            from sklearn.cluster import DBSCAN

            estimator_factory = DBSCAN
        model = estimator_factory(
            eps=1.0 - similarity_threshold, min_samples=min_concepts, metric="cosine"
        )
    elif algorithm.lower() == "hierarchical":
        if estimator_factory is None:
            from sklearn.cluster import AgglomerativeClustering

            estimator_factory = AgglomerativeClustering
        model = estimator_factory(
            n_clusters=max(2, min(size // min_concepts, size // 2)),
            metric="cosine",
            linkage="average",
        )
    else:
        raise ValueError(f"Unsupported clustering algorithm: {algorithm}")

    groups: dict[int, list[str]] = {}
    for label, name in zip(model.fit_predict(embeddings), concept_names, strict=True):
        if label == -1:
            result.add_outlier(name)
        else:
            groups.setdefault(label, []).append(name)
    for label, group in groups.items():
        if len(group) < min_concepts:
            result.outliers.update(group)
            continue
        if len(group) > max_concepts:
            # Legacy max_concepts is advisory. Never silently discard a large group.
            logger.warning(
                "Cluster %s exceeds max_concepts (%s > %s)",
                label,
                len(group),
                max_concepts,
            )
        result.add_cluster(group)
    return result
