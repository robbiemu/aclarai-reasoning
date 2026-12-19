"""Synthetic, provider-free scoring and concept linking."""

import sys
from unittest.mock import Mock

import pytest
from aclarai_reasoning.concept_linking import (
    classification_prompt,
    eligible_link,
    parse_classification,
    select_candidates,
)
from aclarai_reasoning.evaluation import Evaluation, evaluate_claim


@pytest.mark.parametrize(
    "kind, reply, expected",
    [
        (
            "coverage",
            '{"coverage_score":1,"omitted_elements":[null,{},{"text":17}]}',
            Evaluation(1.0, "success", [{"text": "17", "significance": ""}]),
        ),
        ("entailment", " 0.875\n", Evaluation(0.875, "success")),
        ("decontextualization", "0", Evaluation(0.0, "success")),
    ],
)
def test_packaged_evaluation_without_an_agent_framework(kind, reply, expected):
    complete = Mock(return_value=reply)
    result = evaluate_claim(kind, "c", "Text {literal}", "Source", complete=complete)
    assert result == expected
    prompt, system = complete.call_args.args
    assert "Text {literal}" in prompt and "Source" in prompt
    assert (system is None) == (kind == "decontextualization")


@pytest.mark.parametrize(
    "kind,reply",
    [
        ("coverage", '{"coverage_score":true}'),
        ("coverage", '{"coverage_score":0.1,"omitted_elements":{}}'),
        ("coverage", '{"coverage_score":NaN}'),
        ("coverage", '{"coverage_score":2}'),
        ("coverage", "[]"),
        ("entailment", "Infinity"),
        ("entailment", "NaN"),
        ("entailment", "-0.1"),
        ("decontextualization", "score: 0.5"),
    ],
)
def test_invalid_results_are_held_without_repeating_the_completion(kind, reply):
    complete = Mock(return_value=reply)
    result = evaluate_claim(
        kind, "c", "claim", "source", complete=complete, max_attempts=3
    )
    assert result.score is result.omitted_elements is None
    assert result.status != "success"
    assert complete.call_count == 1


def test_injected_loader_without_yaml(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)
    complete = Mock(return_value="0.7")
    render = Mock(return_value={"template": "user", "system_prompt": "system"})
    assert (
        evaluate_claim(
            "entailment", "id", "claim", "source", load_prompt=render, complete=complete
        ).score
        == 0.7
    )
    complete.assert_called_once_with("user", "system")
    render.return_value = {"template": ""}
    assert (
        evaluate_claim(
            "entailment", "id", "claim", "source", load_prompt=render, complete=complete
        ).score
        is None
    )
    assert complete.call_count == 1


def test_classification_uses_supplied_context_and_preserves_finite_clamps():
    prompt = classification_prompt(
        "A signal", "Beacon", source_sentence="Sent at noon", summary_block="Timing"
    )
    assert '"A signal"' in prompt and '"Beacon"' in prompt
    assert 'Source sentence: "Sent at noon"' in prompt
    assert 'Summary block: "Timing"' in prompt
    assert parse_classification(
        'Answer: {"relation":"SUPPORTS_CONCEPT","strength":2,"entailed_score":-0.2}.'
    ) == {
        "relation": "SUPPORTS_CONCEPT",
        "strength": 1,
        "entailed_score": 0,
        "coverage_score": None,
    }
    assert parse_classification('{"relation":"OTHER","strength":0.9}') is None
    for value in ("NaN", "Infinity", "true", "null"):
        assert (
            parse_classification(
                '{"relation":"SUPPORTS_CONCEPT","strength":' + value + "}"
            )
            is None
        )


def test_claim_quality_cannot_be_replaced_by_similarity_or_classifier_scores():
    rows = [
        ("first", {"concept_id": "c", "normalized_text": "one", "aclarai_id": "a"}),
        ("other", {"text": "two"}),
        ("ignored", {}),
    ]
    assert select_candidates(rows, [0.9, 0.8], 0.9, candidate=lambda *args: args) == [
        ("c", "one", 0.9, None, None, "a")
    ]
    scores = {
        "coverage_score": 0.3,
        "entailed_score": 1,
        "decontextualization_score": 0.1,
    }
    limits = {"min_strength": 0.9, "min_quality": 0.9}
    assert eligible_link("MENTIONS_CONCEPT", 0.9, scores, **limits)
    assert not eligible_link("SUPPORTS_CONCEPT", 1, scores, **limits)
    assert not eligible_link("MENTIONS_CONCEPT", 0.8, scores, **limits)
    assert not eligible_link("MENTIONS_CONCEPT", 1, {}, **limits)
