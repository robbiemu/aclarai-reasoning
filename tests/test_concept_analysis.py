"""Noun phrases, embeddings, similarity and chunking without native dependencies."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from aclarai_reasoning import chunking, concept_detection, embeddings
from aclarai_reasoning.noun_phrases import (
    NounPhraseAnalyzer,
    NounPhraseCandidate,
    candidate_id,
)


def test_phrase_extraction_with_a_local_lemma_provider():
    chunks = [SimpleNamespace(text=part) for part in ("The Beacons!", "", "a", "12")]
    tokens = [
        SimpleNamespace(lemma_=lemma, is_punct=False, is_space=False)
        for lemma in ("the", "beacon!")
    ]
    nlp = Mock(side_effect=[SimpleNamespace(noun_chunks=chunks), tokens])
    analyzer = NounPhraseAnalyzer(nlp)
    result = analyzer.extract_nodes(
        [{"id": "c", "text": "The Beacons!", "node_type": "claim"}, {"id": "s"}]
    )
    assert result.successful_extractions == result.failed_extractions == 1
    assert result.total_phrases_extracted == 1
    (candidate,) = result.candidates
    assert candidate.normalized_text == "the beacon"
    assert candidate.aclarai_id == "c"
    assert candidate_id(candidate) == "claim_c_The Beacons!"
    assert nlp.call_args_list == [call("The Beacons!"), call("the beacons!")]


def test_detector_projects_neighbors_preserves_ties_and_counts():
    candidate = NounPhraseCandidate("Pulse", "pulse", "s", "summary", "s")
    neighbors = concept_detection.similarity_matches(
        candidate,
        [(1, 1), (2, 0.4), (3, 0.9), (4, 0.9), (5, 0.95)],
        {
            1: {"normalized_text": "pulse"},
            2: {"id": "far", "normalized_text": "color"},
            3: {"id": "near", "normalized_text": "beat"},
            4: {"id": "tie", "normalized_text": "heartbeat"},
        },
    )
    assert [m.matched_candidate_id for m in neighbors] == ["far", "near", "tie"]
    merged = concept_detection.detect_action(candidate, neighbors, 0.9)
    assert merged.best_match.matched_candidate_id == "near"
    promoted = concept_detection.detect_action(candidate, neighbors, 0.91)
    assert promoted.confidence == pytest.approx(0.1)
    batch = concept_detection.process_batch(
        [candidate, candidate], detect=Mock(side_effect=[merged, promoted])
    )
    assert batch.merge_rate == batch.promotion_rate == 0.5
    failed = concept_detection.process_batch(
        [candidate], prepare=Mock(side_effect=ValueError("incomplete")), detect=Mock()
    )
    assert failed.error == "incomplete" and not failed.results


def test_missing_embeddings_keep_order_and_no_partial_mutation():
    first, second, third = [
        NounPhraseCandidate(term, term.lower(), "c", "claim", "id")
        for term in ("A", "B", "C")
    ]
    second.embedding = [5.0]
    candidates = [first, second, third]
    with pytest.raises(ValueError):
        embeddings.fill_candidate_embeddings(candidates, embed_batch=lambda _: [[1.0]])
    assert first.embedding is third.embedding is None
    embed = Mock(return_value=[[1.0], [2.0]])
    embeddings.fill_candidate_embeddings(candidates, embed_batch=embed)
    embeddings.fill_candidate_embeddings(candidates, embed_batch=embed)
    embed.assert_called_once_with(["a", "c"])
    assert [item.embedding for item in candidates] == [[1.0], [5.0], [2.0]]


def test_chunk_provenance_and_validation():
    segments = chunking.merge_prefixes(
        ["Long lead:", "continuation", "Next:", "Uppercase", "last"],
        text=str,
        merge=lambda _first, text: text,
        merge_colon_endings=True,
        merge_short_prefixes=False,
        min_chunk_tokens=5,
    )
    assert segments == ["Long lead: continuation", "Next:", "Uppercase", "last"]
    chunks = chunking.numbered_chunks("block", "Original", segments)
    assert chunks[-1].chunk_index == 3 and chunks[-1].original_text == "Original"
    embed = Mock(side_effect=[[0.0], [1.0], [float("inf")], [0.0, 0.5]])
    embedded = embeddings.embed_chunks(
        chunks,
        model_name="fixture",
        embed_batch=lambda rows: embeddings.embed_texts(
            rows, embed=embed, batch_size=3
        ),
    )
    assert [item.chunk_metadata for item in embedded] == chunks
    assert embed.call_args_list == [call(segment) for segment in segments]
    report = embeddings.validate_embeddings(
        embedded, model_name="fixture", expected_dim=1
    )
    assert report["status"] == "warning" and report["invalid_embeddings"] == 1
    assert not report["dimension_consistent"]
    assert not report["dimension_matches_config"]
    with pytest.raises(ValueError):
        embeddings.embed_chunks(chunks, model_name="broken", embed_batch=lambda _: [])


def test_metadata_filters_preserve_rank():
    hits = [({"source": 1}, 0.99), ({"source": 2}, 0.8), ({"source": 2}, 0.4)]
    assert (
        embeddings.filter_hits(hits, threshold=0.8, metadata={"source": 2}) == hits[1:2]
    )
