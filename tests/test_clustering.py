"""Clustering can be tested without importing ML providers or the host."""

from unittest.mock import Mock

import pytest
from aclarai_reasoning.clustering import cluster_concepts, embedding_matrix


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("DBSCAN", {"eps": 0.25, "min_samples": 2, "metric": "cosine"}),
        ("hierarchical", {"n_clusters": 4, "linkage": "average", "metric": "cosine"}),
    ],
)
def test_injected_estimator_keeps_order_and_treats_maximum_as_advisory(
    algorithm, options, caplog
):
    factory = Mock()
    factory.return_value.fit_predict.return_value = [8, 8, -1, 2, 2, 8, 4, 8]
    vectors = [[0.0, float(i)] for i in range(8)]
    result = cluster_concepts(
        vectors,
        list("abcdefgh"),
        algorithm=algorithm,
        min_concepts=2,
        max_concepts=3,
        similarity_threshold=0.75,
        estimator_factory=factory,
    )
    factory.assert_called_once_with(**options)
    factory.return_value.fit_predict.assert_called_once_with(vectors)
    assert result.get_clusters() == {0: ["a", "b", "f", "h"], 1: ["d", "e"]}
    assert result.get_cluster_assignments() == {
        "a": 0,
        "b": 0,
        "f": 0,
        "h": 0,
        "d": 1,
        "e": 1,
    }
    assert result.outliers == {"c", "g"}
    assert "exceeds max_concepts" in caplog.text


def test_empty_inputs_skip_estimator_and_unknown_methods_are_rejected():
    settings = {
        "algorithm": "unknown",
        "min_concepts": 3,
        "max_concepts": 10,
        "similarity_threshold": 0.75,
    }
    assert cluster_concepts([], [], **settings).get_clusters() == {}
    with pytest.raises(ValueError, match="Unsupported clustering algorithm"):
        cluster_concepts([[1.0]], ["a"], **settings)


@pytest.mark.parametrize("algorithm", ["dbscan", "hierarchical"])
def test_real_optional_estimator_on_ordered_vectors(algorithm):
    pytest.importorskip("sklearn.cluster")
    values = {"a": [1, 0], "b": [0.99, 0.01], "c": [0, 1], "d": [0.01, 0.99]}
    matrix, found = embedding_matrix(["c", "a", "d", "missing", "b"], values)
    assert found == ["c", "a", "d", "b"]
    assert matrix.dtype.name == "float32"
    result = cluster_concepts(
        matrix,
        found,
        algorithm=algorithm,
        min_concepts=2,
        max_concepts=4,
        similarity_threshold=0.8,
    )
    assert result.get_clusters() == {0: ["c", "d"], 1: ["a", "b"]}
    assert not result.outliers
