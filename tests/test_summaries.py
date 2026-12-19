"""Summary policies and completion contracts without providers or an application."""

import sys
from unittest.mock import Mock, call

import pytest
from aclarai_reasoning import thresholds
from aclarai_reasoning.prompts import SUBJECT_PROMPTS, prompt_resource
from aclarai_reasoning.summaries import concepts, subjects, tier2


def test_quality_ranking_and_downstream_gates():
    def scored(index, quality) -> dict:
        return {
            "id": index,
            "coverage_score": quality,
            "entailed_score": 1.0,
            "decontextualization_score": 1.0,
        }

    claims = [scored(index, 0.729) for index in range(55)]
    claims.extend([scored(100, None), scored(101, 1.5), scored(102, 1.0)])
    seeds = tier2.seed_claims(claims, 0.85)
    assert [row["id"] for row in seeds] == [102, *range(49)]
    assert not tier2.seed_claims(claims[0:1], 0.95)
    assert thresholds.compute_geometric_mean(None, 1.0, 1.0) is None
    assert thresholds.compute_geometric_mean(1.0, 0.5, 0.25) == pytest.approx(0.5)
    assert thresholds.should_allow_concept_linking(
        0.1, 0.1, 0.1, 0.9, "MENTIONS_CONCEPT"
    )
    assert not thresholds.should_allow_concept_linking(
        None, 0.1, 0.1, 0.9, "MENTIONS_CONCEPT"
    )
    assert not thresholds.should_allow_concept_linking(
        0.1, 0.1, 0.1, 0.9, "SUPPORTS_CONCEPT"
    )
    assert thresholds.should_allow_vault_promotion(1.0, 1.0, 1.0, 1.0)
    assert not thresholds.should_include_in_summaries(1.0, 1.0, None, 0.0)


def test_neighborhood_lookup_limits_and_overlapping_sources():
    seeds = [
        {"text": "First", "source_block_id": "a", "source_block_text": "Original"},
        {"text": "Duplicate", "source_block_id": "b"},
        {"text": "Unresolved"},
        {"text": "Underfilled"},
        {"text": "Last"},
        {"text": "Beyond limit"},
    ]
    search = Mock(
        side_effect=[
            ["", "a", "b", "b"],
            RuntimeError("lookup failed"),
            ["a", "c"],
            ["c", "d", "e"],
        ]
    )
    resolve = Mock(side_effect=[([{"text": "1"}], []), ([], [{"text": "2"}])])
    groups = tier2.neighborhoods(seeds, search=search, resolve=resolve, max_groups=5)
    assert search.call_args_list == [
        call("Original"),
        call("Unresolved"),
        call("Underfilled"),
        call("Last"),
    ]
    assert resolve.call_args_list == [call(["a", "b"]), call(["d", "e"])]
    assert [group.all_texts for group in groups] == [["1"], ["2"]]
    assert groups[0].group_context == "Semantic neighborhood for: First..."


def test_tier2_prompt_source_identity_and_bounded_links():
    group = tier2.SummaryInput(
        claims=[{"text": "A", "source_block_id": "z"}, {"text": "  "}],
        sentences=[
            {"text": "A", "source_block_id": "y"},
            {"text": "B", "source_block_id": "z"},
        ],
    )
    assert group.all_texts == ["A", "A", "B"]
    assert group.source_block_ids == ["z", "y"]
    complete = Mock(return_value="  Summary\n")
    assert tier2.summarize(group, complete) == "Summary"
    assert "1. A\n2. A\n3. B" in complete.call_args.args[0]
    with pytest.raises(ValueError, match="No content"):
        tier2.summarize(tier2.SummaryInput(), complete)
    complete.assert_called_once()
    links = {
        "c": [
            {"concept_text": "Ignored", "strength": 0.1},
            {"concept_text": " Alpha ", "strength": 0.8},
            {"concept_text": "Beta", "strength": 1.0},
            {"concept_text": "Gamma", "strength": 0.7},
        ],
        "d": [
            {"concept_text": "Beta"},
            {"concept_text": ""},
            {"concept_text": "Delta"},
        ],
    }
    assert tier2.linked_concepts(links) == ["Beta", "Alpha", "Gamma", "Delta"]


def test_concept_examples_claim_gate_and_retrieval_responses():
    context = {
        "claims": [{"text": "Claim", "aclarai_id": "c"}, "Extra"],
        "summaries": [{"text": "Summary", "aclarai_id": "s"}],
        "related_concepts": ["Clock"],
    }
    sections = concepts.concept_sections("Topic", context, max_examples=1)
    assert sections.definition == "This concept represents: Topic"
    assert sections.examples == (("Claim", "c"), ("Summary", "s"))
    assert concepts.concept_sections("Topic", context, max_examples=0).examples is None
    assert concepts.concept_sections("Topic", {}, max_examples=0).examples == ()
    assert sections.related_concepts == ("Clock",)
    assert (
        concepts.concept_sections(
            "Topic", context, include_see_also=False
        ).related_concepts
        is None
    )
    assert concepts.should_skip({"summaries": ["Text"]}, skip_if_no_claims=True)
    assert not concepts.should_skip({}, skip_if_no_claims=False)
    assert concepts.parse_response("- One\n\n * Two  ") == ["One", "Two"]
    assert concepts.parse_response(["Item"]) == ["Item"]
    assert concepts.parse_response(None) == []


def test_concept_completion_context_and_identity():
    complete = Mock(return_value="  Summary ")
    context = {"claims": ["Fact"], "related_utterances": [{"text": "Utterance"}]}
    result = concepts.generate_concept(
        "Example", context, concept_id="assigned", version=0, complete=complete
    )
    assert result == "Summary"
    prompt = complete.call_args.args[0]
    assert "- Fact" in prompt and "- Utterance" in prompt
    assert "<!-- aclarai:id=assigned ver=0 --> and ^assigned" in prompt


def test_cluster_order_and_coherence_rules():
    assignments = {"One": 2, "Two": 1, "Three": 2}
    groups = subjects.group_clusters(assignments)
    assert list(groups) == [2, 1]
    assert groups[2] == ["One", "Three"]
    assert subjects.subject_name([]) == "Untitled Subject"
    assert subjects.subject_name(groups[2]) == "One & Three"
    assert subjects.subject_name(list("abcd")) == "a & Related Topics"
    limits = {"min_concepts": 2, "max_concepts": 3, "skip_if_incoherent": True}
    assert subjects.should_skip(groups[2], {"web_context": "alone"}, **limits)
    assert not subjects.should_skip(groups[2], {"common_summaries": ["s"]}, **limits)
    assert subjects.should_skip(groups[1], {"shared_claims": ["c"]}, **limits)
    assert subjects.should_skip(list("abcd"), {"shared_claims": ["c"]}, **limits)
    outline = subjects.template_sections(groups[2], {"shared_claims": ["c", "d"]})
    assert "2 claims" in outline.threads
    assert list(outline.blurbs) == groups[2]


def test_packaged_subject_templates_and_independent_model_fallback():
    assert len(SUBJECT_PROMPTS) == 3
    for name in SUBJECT_PROMPTS:
        assert prompt_resource(name).is_file()
    with pytest.raises(FileNotFoundError):
        prompt_resource("other")
    complete = Mock(
        side_effect=[" Definition ", " A ", RuntimeError("offline"), " - Thread "]
    )
    writer = subjects.SubjectWriter(complete)
    result = writer.generate(
        "Heading",
        ["One", "Two"],
        {
            "shared_claims": [{"text": "First", "related_concepts": ["One"]}],
            "common_summaries": [{"text": "Second", "related_concepts": ["Two"]}],
            "web_context": "Extra",
        },
    )
    assert result == subjects.SubjectSections(
        "Definition", {"One": "A", "Two": "A key component of Heading"}, "- Thread"
    )
    definition, first, second, threads = [c.args[0] for c in complete.call_args_list]
    assert "Heading" in definition and "Extra" in definition
    assert "First" in first and "Second" not in first
    assert "Second" in second and "First" not in second
    assert "First (relates to: One)" in threads
    assert "Second (relates to: Two)" in threads


def test_injected_renderer_and_templates_need_no_yaml_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(ImportError, match="aclarai-reasoning"):
        subjects.SubjectWriter(str)
    assert subjects.template_sections([], {}).threads.endswith("semantic similarity")
    render = Mock(return_value="Prompt")
    writer = subjects.SubjectWriter(
        lambda prompt: f"Response to {prompt}", render=render
    )
    sections = writer.generate("Heading", ["One"], {})
    assert (
        sections.definition
        == sections.blurbs["One"]
        == sections.threads
        == "Response to Prompt"
    )
    assert [invocation.args[0] for invocation in render.call_args_list] == list(
        SUBJECT_PROMPTS
    )
    assert (
        render.call_args_list[1].kwargs["context_info"]
        == "No specific context available."
    )
    assert (
        render.call_args_list[-1].kwargs["web_context"] == "No web context available."
    )


@pytest.mark.parametrize(
    "name",
    ["coverage_evaluation", "entailment_evaluation", "decontextualization_evaluation"],
)
def test_evaluation_templates_render_once_with_separate_instructions(name):
    from aclarai_reasoning.prompts import load_prompt_template

    values = {"source_text": "Keep {claim_text}", "claim_text": "A {synthetic} claim"}
    prompt = load_prompt_template(name, return_dict=True, **values)
    assert prompt["system_prompt"]
    assert "A {synthetic} claim" not in prompt["system_prompt"]
    assert prompt["template"] == load_prompt_template(name, **values)
    assert all(value in prompt["template"] for value in values.values())
    with pytest.raises(ValueError, match="claim_text"):
        load_prompt_template(name, source_text="alone")
