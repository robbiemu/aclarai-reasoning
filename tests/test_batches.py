"""Splitting work is a scheduling decision, never an evidence boundary."""

import json
from dataclasses import replace

import pytest
from aclarai_contracts import Evidence, Ref, Scope, from_dict, to_dict

from aclarai_reasoning import (
    BatchAnalysis,
    analyze_batch,
    consolidate_references,
    correction_support,
    finish_batches,
    model_prompt,
    prior_omission_checkpoint,
    requires_correction,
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


CLAIM = "The survey looked unanimous because missing ballots were omitted."
AUDIT = "An audit found that the missing ballots were counted."
CLOSED = "The survey closed after ten days."


@pytest.mark.parametrize("include_audit", [False, True])
def test_joint_observation_cites_and_explains_same_source_audit(include_audit):
    claim, audit = rows(CLAIM, AUDIT)
    audit = replace(audit, tags=("audited",))
    other = Evidence(Ref(SCOPE, "b", "1", "r1"), CLOSED)
    support = (claim, audit, other) if include_audit else (claim, other)
    joint = synthesize(support)
    direct = synthesize((other,))
    groups = (resume((claim, audit), 1), direct, joint)
    evidence = (claim, audit, other)
    assert requires_correction(evidence)
    pages = consolidate_references(evidence, groups)
    assert pages == consolidate_references(evidence[::-1], groups[::-1])
    affected = [p for p in pages if {claim.ref, other.ref} <= set(p.citations)]
    assert {p.kind for p in affected} == {"synthesis", "topic", "subject", "concept"}
    for page in affected:
        assert set(page.citations) == {claim.ref, audit.ref, other.ref}
        assert len(page.citations) == 3 and "audited" in page.tags
        assert "The missing inputs never enter" not in page.body
        if not include_audit or page.kind != "topic":
            assert "An omission has not been established." in page.body
    assert joint == synthesize(support)
    assert next(p for p in pages if p.id == direct[0].id).citations == (other.ref,)


def test_counting_statement_is_not_a_retraction_in_another_source():
    claim, audit = rows(CLAIM, AUDIT)
    other = Evidence(Ref(SCOPE, "b", "1", "r1"), CLOSED)
    unrelated = replace(audit, ref=replace(audit.ref, source_id="b"))
    evidence = (claim, other, unrelated)
    assert not correction_support(evidence)
    assert not requires_correction(evidence)
    joint = synthesize((claim, other))
    assert consolidate_references(evidence, (joint,)) == consolidate_references(
        (claim, other), (joint,)
    )
    assert "The missing inputs never enter" in joint[0].body


def test_corrections_are_deterministic_and_preserve_explicit_retractions():
    claim, audit, later, tail = rows(CLAIM, AUDIT, AUDIT, CLOSED)
    assert correction_support((later, audit, claim)) == {claim.ref: audit}
    retraction = replace(tail, conditions="The result was retracted.")
    expected = {e.ref: retraction for e in (claim, audit, retraction)}
    assert correction_support((claim, audit, retraction)) == expected
    assert correction_support((retraction, audit, claim)) == expected


@pytest.mark.parametrize("cite_audit", [False, True])
def test_ballot_audit_cannot_qualify_another_sources_beacon_claim(cite_audit):
    claim, audit, closed = rows(CLAIM, AUDIT, CLOSED)
    beacon = Evidence(
        Ref(SCOPE, "beacon", "1", "r1"),
        "The display stayed green because silent beacons were omitted from the total.",
    )
    detail = audit if cite_audit else closed
    observation = synthesize((detail, beacon))
    expected = consolidate_references((detail, beacon), (observation,))
    # A contains both a disputed claim and a fact cited alongside B's claim.
    # Only B's claim appears in this observation.
    actual = consolidate_references((claim, audit, closed, beacon), (observation,))
    assert actual == expected
    assert all("An omission has not been established" not in p.body for p in actual)


def test_audit_scope_does_not_depend_on_the_order_of_observations():
    claim, audit, measure = rows(CLAIM, AUDIT, RESULT)
    second = Evidence(Ref(SCOPE, "b", "1", "r1"), OTHER)
    log = Evidence(Ref(SCOPE, "c", "1", "r1"), CLOSED)
    records = (claim, audit, measure, second, log)
    valid = synthesize((measure, second))
    disputed = synthesize((claim, log))
    pages = consolidate_references(records, (valid, disputed))
    assert pages == consolidate_references(records[::-1], (disputed, valid))
    related = [p for p in pages if second.ref in p.citations]
    assert len(related) == 4
    assert all(audit.ref not in p.citations for p in related)
    assert all("An omission has not been established" not in p.body for p in related)
    assert all(audit.ref in p.citations for p in pages if log.ref in p.citations)


BEACON = "The display stayed green because silent beacons were omitted from the total."
CHECK = "A systems audit found that the silent beacons were counted."
WARNING = "An omission has not been established."


@pytest.mark.parametrize("audits", [(AUDIT,), (AUDIT, CHECK), (CHECK, AUDIT)])
@pytest.mark.parametrize("ballot", [CLAIM, CLOSED])
def test_joint_beacon_synthesis_only_cites_a_matching_audit(ballot, audits):
    mixed = rows(ballot, BEACON, *audits)
    beacon = mixed[1]
    log = Evidence(Ref(SCOPE, "log", "0", "r1"), "The beacon test ran for two hours.")
    joint = synthesize((beacon, log))
    groups = (resume(mixed, 1), synthesize((log,)), joint)
    pages = consolidate_references((*mixed, log), groups)
    assert pages == consolidate_references((log, *mixed[::-1]), groups[::-1])
    page = next(p for p in pages if p.id == joint[0].id)
    expected = {beacon.ref, log.ref} | {e.ref for e in mixed if e.text == CHECK}
    assert set(page.citations) == expected
    assert (WARNING in page.body) == (CHECK in audits)
    assert ("The missing inputs never enter" in page.body) == (CHECK not in audits)


def test_both_correcting_audits_from_one_parent_are_cited_in_unit_order():
    ballot, beacon, check, audit, duplicate = items = rows(
        CLAIM, BEACON, CHECK, AUDIT, CHECK
    )
    assert correction_support(items[::-1]) == {ballot.ref: audit, beacon.ref: check}
    joint = synthesize((ballot, beacon))
    pages = consolidate_references(items, (joint,))
    assert all(
        page.citations == (ballot.ref, beacon.ref, check.ref, audit.ref)
        for page in pages
    )
    retraction = replace(duplicate, conditions="The result was retracted.")
    assert all(
        e == retraction for e in correction_support((*items[:-1], retraction)).values()
    )


@pytest.mark.parametrize(
    "unrelated",
    [
        "An audit found that the silent sensors were counted.",
        "An audit found that the missing ballots were counted. Silent beacons were nearby.",
        "An audit found that the silent backup beacons were counted.",
        "An audit found that the missing ballots were counted and silent beacons were offline.",
        "The missing ballots were counted with silent beacons nearby.",
        "A systems audit found that the backup beacons were not excluded.",
        "The backup beacons that were silent were counted.",
    ],
)
def test_unrelated_count_does_not_change_direct_or_resumed_synthesis(unrelated):
    mixed = rows(BEACON, unrelated)
    assert not correction_support(mixed)
    assert requires_correction(mixed)  # Preserve the policy for optional inference.
    fresh = synthesize(
        mixed, group_id="group", model=lambda _: pytest.fail("model invoked")
    )
    assert resume(mixed, 1) == fresh
    assert WARNING not in fresh[0].body
    old = prior_omission_checkpoint(mixed, group_id="group")
    assert WARNING in old[0].body
    assert consolidate_references(mixed, (old,)) == consolidate_references(
        mixed, (fresh,)
    )


@pytest.mark.parametrize(
    "audit",
    [
        "Absent BEACONS were never excluded.",
        "Beacons were never excluded.",
        "The silent beacons weren't omitted.",
        "The audit didn't exclude the silent beacons.",
        "The missing beacons were included in the tally.",
        "The audit counted all the silent beacons as part of the total.",
    ],
)
def test_count_matches_the_population_across_absence_phrasing(audit):
    beacon, count = rows(BEACON, audit)
    assert correction_support((count, beacon)) == {beacon.ref: count}
    assert WARNING in resume((beacon, count), 1)[0].body


def test_direct_counterexample_uses_the_relevant_count_even_when_both_are_cited():
    pages = resume(rows(BEACON, AUDIT, CHECK), 1)
    assert WARNING in pages[0].body
    assert CHECK in pages[0].body and AUDIT not in pages[0].body
    assert CHECK in pages[-1].body


@pytest.mark.parametrize(
    "claim",
    [
        BEACON.replace("silent beacons", "silent backup beacons"),
        BEACON.replace("silent beacons", "the backup beacons that stopped reporting"),
    ],
)
@pytest.mark.parametrize(
    "count",
    [
        "A systems audit found that the backup beacons were not excluded.",
        "The backup beacons that were silent were counted.",
        "An audit counted the missing backup beacons.",
    ],
)
def test_audits_retain_the_full_population_name(claim, count):
    report, unrelated, audit = rows(claim, BEACON, count)
    assert correction_support((report, unrelated, audit)) == {report.ref: audit}


def test_count_excludes_the_surrounding_context_in_both_directions():
    ballot, beacon, count = rows(
        CLAIM,
        BEACON,
        "An audit found that the missing ballots were counted and silent beacons were offline.",
    )
    assert correction_support((ballot, beacon, count)) == {ballot.ref: count}


@pytest.mark.parametrize("cited", [False, True])
def test_upgraded_conflict_matches_the_fresh_reading_even_with_a_real_audit(cited):
    items = rows(
        BEACON, AUDIT, "An audit found that the missing sensors were counted.", CHECK
    )
    subset = items if cited else items[:-1]
    prior = prior_omission_checkpoint(subset, group_id="group")
    fresh = resume(subset, 1)
    assert CHECK not in prior[0].body
    assert consolidate_references(items, (prior,)) == consolidate_references(
        items, (fresh,)
    )


@pytest.mark.parametrize(
    "audit",
    [
        "An audit found that ballots that were missing were counted.",
        "The missing beacons were never counted.",
        "An audit found that no silent beacons were counted.",
    ],
)
def test_unrelated_or_negated_count_cannot_dispute_a_relative_clause(audit):
    claim = "The display stayed green because beacons that were silent were omitted from the total."
    assert not correction_support(rows(claim, audit))
    assert correction_support(rows(claim, CHECK))


@pytest.mark.parametrize(
    "inputs",
    ["silent beacons and missing ballots", "missing ballots and silent beacons"],
)
def test_each_population_can_share_a_count_or_an_omission(inputs):
    claim, beacon, both, audit, count, shared = rows(
        CLAIM,
        BEACON,
        BEACON.replace("silent beacons", inputs),
        AUDIT,
        CHECK,
        f"An audit found that {inputs} were counted.",
    )
    assert correction_support((claim, beacon, shared)) == {
        claim.ref: shared,
        beacon.ref: shared,
    }
    assert correction_support((both, count)) == {both.ref: count}
    assert correction_support((both, audit)) == {both.ref: audit}


def test_contextual_count_does_not_name_the_omitted_population():
    event, audit, count = rows(
        BEACON.rstrip(".") + " after missing ballots were counted.", AUDIT, CHECK
    )
    assert not correction_support((event, audit))
    assert correction_support((event, audit, count)) == {event.ref: count}


@pytest.mark.parametrize(
    "context",
    [
        " Missing ballots were counted only once.",
        " The missing ballots were counted outside the room.",
    ],
)
def test_incidental_counts_in_other_sentences_do_not_create_omission_claims(context):
    assert not correction_support(rows(BEACON + context, AUDIT))


@pytest.mark.parametrize(
    "audit",
    [
        "The missing signals from the beacons were counted.",
        AUDIT + " It is unclear whether the silent beacons were counted.",
        AUDIT + " Someone asked whether silent beacons were counted.",
    ],
)
def test_indirect_or_tentative_mention_is_not_a_count(audit):
    assert not correction_support(rows(BEACON, audit))


@pytest.mark.parametrize(
    "claim, count",
    [
        (
            "A survey appeared unanimous after members who quit responding dropped out of the total.",
            "An audit found that the members who quit responding were counted.",
        ),
        (
            "Sensors that stopped transmitting dropped out of the calculation, so the status board still showed all clear.",
            "An audit found that the sensors that stopped transmitting were counted.",
        ),
        (
            "Sensors that stopped transmitting dropped out of the calculation, so the status board still showed all clear.",
            "An audit found that the missing sensors were counted.",
        ),
        (
            "The display stayed green because silent sensors vanished from the total.",
            "An audit found that the missing sensors were counted.",
        ),
    ],
)
def test_intransitive_exclusion_keeps_its_population(claim, count):
    report, unrelated, audit = rows(claim, AUDIT, count)
    assert correction_support((report, unrelated, audit)) == {report.ref: audit}
    assert WARNING in resume((report, audit), 1)[0].body


def test_old_conflict_orders_examples_across_sources():
    scope = Scope("hindsight", "lab")

    def fact(source, unit, text):
        return Evidence(Ref(scope, source, unit, "r1"), text)

    a = "An audit found that the missing ballots were counted."
    b = "A systems audit found that the silent beacons were counted."
    failure = "Three backup beacons failed to report."
    items = (
        fact("display", "3", failure),
        fact("display", "4", b),
        fact(
            "survey",
            "1",
            "The survey likely looked unanimous because missing ballots were omitted.",
        ),
        fact("survey", "2", a),
    )
    old = prior_omission_checkpoint(items, group_id="joint")[0]
    now = synthesize(items, group_id="joint")[0]
    assert f"“{a}” “{b}”" in old.body
    assert f"“{a}” “{failure}”" in now.body


@pytest.mark.parametrize("correction", [AUDIT, "The reported result was retracted."])
def test_verified_join_is_the_only_shared_correction_scope(correction):
    # An independent source may even have the same string ID as the turn.
    (claim,) = rows(CLAIM)
    check = Evidence(Ref(SCOPE, "b", "001", "r1"), correction)
    independent = Evidence(Ref(SCOPE, "turn", "002", "r1"), CLAIM)
    scopes = {"a": "turn", "b": "turn"}
    pair = (claim, check)
    all_items = (*pair, independent)
    assert claim.ref not in correction_support(all_items)
    support = correction_support(all_items, correction_scopes=scopes)
    assert support[claim.ref] == check and independent.ref not in support
    assert requires_correction(pair, correction_scopes=scopes)
    direct = synthesize(pair, group_id="group", correction_scopes=scopes)
    assert direct == finish_batches(
        pair,
        tuple(analyze_batch((e,)) for e in pair),
        group_id="group",
        correction_scopes=scopes,
    )
    assert direct[0].citations == (claim.ref, check.ref)
    assert "An omission has not been established" in direct[0].body
    old = synthesize(pair, group_id="group")
    joint = synthesize((claim, independent), group_id="joint")
    pages = consolidate_references(all_items, (old, joint), correction_scopes=scopes)
    updated = next(p for p in pages if p.id == old[0].id)
    assert "An omission has not been established" in updated.body
    assert check.ref in next(p for p in pages if p.id == joint[0].id).citations
    assert pages == consolidate_references(
        all_items, (direct, joint), correction_scopes=scopes
    )
