import json
import re
from dataclasses import replace

import pytest
from aclarai_contracts import Evidence, Ref, Scope, Status
from aclarai_reasoning import originals, synthesize

SCOPE = Scope("provider", "synthetic", ("permitted",))
A = Evidence(
    Ref(SCOPE, "document", "unit", "123"),
    "Manual sampling reduced waste during heat.",
    "under high temperatures",
    tags=("permitted", "extra"),
)
B = replace(A, ref=Ref(SCOPE, "other", "other", "456"))
OBSERVATION = Evidence(
    Ref(SCOPE, "document", "combined", "246"),
    "The observation summarizes both.",
    tags=SCOPE.tags,
    kind="observation",
    sources=(A.ref, B.ref),
)


def test_preserve_independent_backing_units():
    assert originals((OBSERVATION, A, B, A)).items == (A, B)
    pages = synthesize((OBSERVATION, A, B, A), group_id="current")
    assert pages == synthesize((B, A), group_id="current")
    assert {p.kind for p in pages} == {"synthesis", "topic", "concept", "subject"}
    for p in pages:
        assert p.citations == (A.ref, B.ref)
        assert "observation summarizes" not in p.body
        assert p.origin == "derived"
        assert "extra" in p.tags
        linked = set(re.findall(r"\[\[generated:([^|]+)", p.body))
        assert linked and linked <= {t.id for t in pages if t != p}


def test_invalid_sources():
    invalid = [
        ((OBSERVATION, A), Status.INCOMPLETE),
        ((replace(OBSERVATION, sources=(OBSERVATION.ref,)),), Status.INCOMPLETE),
        ((replace(A, valid=False),), Status.STALE),
        ((A, replace(A, ref=replace(A.ref, revision="2"))), Status.STALE),
        ((replace(A, tags=()),), Status.DENIED),
        ((A, replace(B, ref=replace(B.ref, scope=Scope("other", "x")))), Status.DENIED),
    ]
    for facts, status in invalid:
        assert originals(facts).status == status
        assert not synthesize(facts)
    assert not synthesize((replace(A, text="TODO"),))
    assert not synthesize(())


def test_revision_identity_and_scope():
    before = synthesize((A,))
    update = replace(
        A,
        ref=replace(A.ref, revision="678"),
        text="Manual sampling increased waste during heat.",
    )
    after = synthesize((update,))
    assert [p.id for p in before] == [p.id for p in after]
    assert before[0].body != after[0].body
    assert "favors" not in after[0].body
    assert "favors" not in synthesize((A, replace(update, ref=B.ref)))[0].body
    assert before == synthesize((replace(A, metadata={"title": "rename"}),))
    assert (
        before[0].id
        != synthesize(
            (replace(A, ref=replace(A.ref, scope=Scope("provider", "alt"))),)
        )[0].id
    )


def test_derived_content_is_inert():
    p = synthesize(
        (
            replace(
                A, text="The sensor failed because ![[other]] <img src=x> was inserted."
            ),
        )
    )[0]
    assert "<img" not in p.body and "[[other" not in p.body


READING = {
    "evidence": [0],
    "interpretation": "Sampling may reduce waste under heat stress.",
    "uncertainty": "Humidity might differ.",
    "test": "Vary only humidity.",
}


def test_limited_model():
    sent = []

    def model(prompt):
        sent.append(prompt)
        return json.dumps(READING)

    p = synthesize((replace(A, metadata={"hidden": "unavailable"}),), model=model)[0]
    (prompt,) = sent
    assert A.text in prompt and A.conditions in prompt
    assert "synthetic" not in prompt and "unavailable" not in prompt
    assert READING["interpretation"] in p.body
    with pytest.raises(ValueError):
        synthesize((replace(A, text=A.text * 500),), model=model)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "output",
    [
        "no",
        "{}",
        json.dumps({**READING, "evidence": []}),
        json.dumps({**READING, "evidence": [False]}),
        json.dumps({**READING, "evidence": [0, 0]}),
        json.dumps({**READING, "test": "[[other]]"}),
        json.dumps({**READING, "extra": "ignored"}),
        json.dumps({**READING, "test": " "}),
    ],
)
def test_malformed_output(output):
    with pytest.raises(ValueError):
        synthesize((A,), model=lambda _: output)


def test_context_qualifies_an_existing_trial_and_does_not_replace_its_concept():
    context = replace(
        A, ref=replace(A.ref, unit_id="earlier"), text="The heat lasted thirty minutes."
    )
    before = synthesize((A,))
    after = synthesize((context, A))
    assert after == synthesize((A, context, context))
    assert [p.id for p in after] == [p.id for p in before]
    assert all(p.citations == (context.ref, A.ref) for p in after)
    assert "thirty minutes" in after[0].body
    assert "favors manual sampling" in after[0].body
    (concept,) = [p for p in after if p.kind == "concept"]
    assert concept.title == "Manual sampling" and A.text in concept.body
    disputed = replace(context, text="The original findings were withdrawn.")
    assert "favors" not in synthesize((A, disputed))[0].body


def test_context_qualifies_an_existing_mechanism():
    context = replace(
        A,
        ref=replace(A.ref, unit_id="earlier"),
        text="There were fifteen participants.",
    )
    event = replace(
        A, text="The poll looked unanimous because it ignored missing ballots."
    )
    before = synthesize((event,))
    after = synthesize((context, event))
    assert [p.id for p in after] == [p.id for p in before]
    (concept,) = [p for p in after if p.kind == "concept"]
    assert concept.title == "Selection bias" and event.text in concept.body


@pytest.mark.parametrize(
    "followup, corroborates",
    [
        (
            "The missing forms belonged to the required sample. Excluding them was incorrect.",
            True,
        ),
        ("An audit confirmed the omitted forms were part of the expected set.", True),
        ("The missing forms did not belong to the required sample.", False),
        ("The missing forms might have been members of the expected sample.", False),
        ("The account that forms were omitted was incorrect.", False),
        ("The omitted deliveries were part of the required shipment.", False),
        (
            "The omitted forms were part of the required sample, but that finding was retracted.",
            False,
        ),
    ],
)
def test_population_membership_is_not_a_second_outcome(followup, corroborates):
    event = replace(
        A, text="The report looked positive because missing forms were ignored."
    )
    audit = replace(A, ref=replace(A.ref, unit_id="earlier"), text=followup)
    pages = synthesize((audit, event))
    assert pages == synthesize((event, audit))
    assert all(p.citations == (audit.ref, event.ref) for p in pages)
    assert ("belonged in the count" in pages[0].body) == corroborates
    if corroborates:
        assert [p.id for p in pages] == [p.id for p in synthesize((event,))]
        (concept,) = [p for p in pages if p.kind == "concept"]
        assert concept.title == "Selection bias" and event.text in concept.body
        assert followup in pages[0].body


def test_explicit_subject_in_other_domains():
    record = replace(
        A, text="The cedar canopy provides shelter for migrating birds.", conditions=""
    )
    pages = synthesize((record,))
    (concept,) = [p for p in pages if p.kind == "concept"]
    assert concept.title == "Cedar canopy" and record.text in concept.body
    assert all(p.citations == (record.ref,) for p in pages)


@pytest.mark.parametrize(
    "finding",
    [
        "An audit found that the missing ballots were counted.",
        "The survey explanation was retracted.",
        "Absent ballots were never excluded.",
    ],
)
def test_disputed_population_explanation(finding):
    initial = replace(
        A, text="The survey looked unanimous because missing ballots were omitted."
    )
    audit = replace(A, ref=replace(A.ref, unit_id="z"), text=finding)

    def forbidden(_prompt):
        pytest.fail("A disputed explanation reached interpretation")

    pages = synthesize((initial, audit), model=forbidden)
    assert pages == synthesize((audit, initial))
    assert pages[0].body.index(finding) < pages[0].body.index(initial.text)
    assert "disputes" in pages[0].body
    assert all(
        "Selection bias" not in p.body and p.citations == (initial.ref, audit.ref)
        for p in pages
    )
