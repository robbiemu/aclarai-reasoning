"""Splitting work is a scheduling decision, never an evidence boundary."""

import json
from dataclasses import replace

import pytest
from aclarai_contracts import Evidence, Ref, Scope, from_dict, to_dict

from aclarai_reasoning import (
    BatchAnalysis,
    analyze_batch,
    consolidate_references,
    finish_batches,
    model_prompt,
    synthesize,
)

SCOPE = Scope("reader", "lab")
RESULT = "Adaptive retries improved continuity during brief failures."
OTHER = "Adaptive retries improved continuity during sustained failures."


def rows(*texts):
    return tuple(
        Evidence(Ref(SCOPE, "a", f"{i:03}", "r1"), text) for i, text in enumerate(texts)
    )


def resume(items, size):
    parts = tuple(
        analyze_batch(items[i : i + size]) for i in range(0, len(items), size)
    )
    serialized = json.dumps(to_dict(parts))
    return finish_batches(
        items,
        from_dict(tuple[BatchAnalysis, ...], json.loads(serialized)),
        group_id="group",
    )


@pytest.mark.parametrize(
    "texts",
    [
        [RESULT] * 24 + [OTHER],
        [RESULT, "Fixed retries improved throughput when the load spiked."],
        [RESULT, "Adaptive retries reduced continuity during brief failures."],
        [
            "The survey looked unanimous because missing ballots were omitted.",
            "An audit found that the missing ballots were counted.",
        ],
        [
            "The display stayed green because silent beacons were omitted from the total.",
            "The silent beacons belonged to the required sample.",
        ],
        ["A decision was made.", "We chose adaptive retries."],
        ["Mercury is a planet.", "It may be visible at night."],
        ["We", RESULT],
        [RESULT, "TODO"],
    ],
)
def test_resume_preserves_the_complete_reading(texts):
    items = rows(*texts)
    expected = synthesize(items, group_id="group")
    for size in (1, 2, 24, 25):
        assert resume(items, size) == expected


def test_consolidated_comparison_is_invariant():
    a = rows(*([RESULT] * 25))
    b = Evidence(Ref(SCOPE, "b", "1", "r1"), OTHER)
    second = synthesize((b,))
    pages = consolidate_references((*a, b), (synthesize(a, group_id="group"), second))
    assert any(p.kind == "concept" and len(p.citations) == 26 for p in pages)
    assert any(p.kind == "synthesis" and len(p.citations) == 26 for p in pages)
    for size in (1, 24, 25):
        assert consolidate_references((*a, b), (resume(a, size), second)) == pages


def test_mismatched_revisions_and_incomplete_coverage_are_rejected():
    items = rows(RESULT, OTHER)
    a, b = (analyze_batch((item,)) for item in items)
    for parts in ((a,), (b, a), (a, a), (a, b, b), ()):
        with pytest.raises(ValueError):
            finish_batches(items, parts)
    for changed in (
        replace(items[1], text=RESULT),
        replace(items[1], valid=False),
        replace(items[1], tags=("changed",)),
    ):
        with pytest.raises(ValueError):
            finish_batches((items[0], changed), (a, b))
    with pytest.raises(ValueError):
        analyze_batch(items[::-1])


@pytest.mark.parametrize("count", [2, 25])
@pytest.mark.parametrize("size", [1, 24, 25])
def test_retraction_in_conditions_qualifies_both_overviews(count, size):
    items = rows(*([RESULT] * (count - 1)), "The trial ran for 30 minutes.")
    items = (
        *items[:-1],
        replace(
            items[-1],
            conditions="The reported improvement was retracted after calibration.",
        ),
    )
    group = resume(items, size)
    assert "premature" in next(p.body for p in group if p.kind == "synthesis")
    pages = consolidate_references(items, (group,))
    for kind in ("subject", "concept"):
        page = next(p for p in pages if p.kind == kind)
        assert "A correction changes" in page.body
        assert "describes a benefit" not in page.body
        assert page.citations == tuple(e.ref for e in items)


def test_restored_classifications_are_bound_to_the_evidence():
    items = rows(
        "The survey looked unanimous because missing ballots were omitted.",
        "An audit found that the missing ballots were counted.",
    )
    a, b = (to_dict(analyze_batch((item,))) for item in items)
    b["facts"] = a["facts"]
    parts = from_dict(tuple[BatchAnalysis, ...], json.loads(json.dumps([a, b])))
    with pytest.raises(ValueError, match="changed"):
        finish_batches(items, parts)


def test_prompt_identity_matches_the_actual_adapter():
    items = rows(RESULT, OTHER)
    seen = []

    def capture(prompt):
        seen.append(prompt)
        raise RuntimeError("captured")

    with pytest.raises(RuntimeError, match="captured"):
        synthesize(items[::-1], model=capture)
    assert seen == [model_prompt(items)]


@pytest.mark.parametrize("field", ["text", "conditions"])
def test_partial_observation_cannot_reinstate_retracted_results(field):
    a, alternative, tail = rows(
        RESULT,
        "Fixed retries improved continuity during brief failures.",
        "The trial ran for 30 minutes.",
    )
    correction = replace(
        tail,
        **{field: "The improvement was retracted after calibration."},
        tags=("review",),
    )
    b = Evidence(Ref(SCOPE, "b", "1", "r1"), OTHER)
    source = (a, alternative, correction)
    joint = synthesize((a, b))
    valid = synthesize((b,))
    groups = (resume(source, 1), valid, joint)
    pages = consolidate_references((*source, b), groups)
    assert pages == consolidate_references((b, *source[::-1]), groups[::-1])
    assert any(p.id == valid[0].id and "The evidence favors" in p.body for p in pages)
    for kind in ("synthesis", "topic"):
        before = next(p for p in joint if p.kind == kind)
        page = next(
            p
            for p in pages
            if p.kind == kind and a.ref in p.citations and b.ref in p.citations
        )
        assert correction.ref not in before.citations
        assert set(page.citations) == {a.ref, b.ref, correction.ref}
        assert "review" in page.tags
        assert "A correction changes" in page.body
        assert "The evidence favors" not in page.body
    for title in ("Adaptive retries", "Retry strategies"):
        page = next(p for p in pages if p.title == title)
        assert correction.ref in page.citations
        assert "A correction changes" in page.body
        assert "The reported benefit" not in page.body
