"""Product-level evidence tests across independent conversations and reader groups."""

from dataclasses import replace

import pytest
from aclarai_contracts import Document, Evidence, Page, Passage, Ref, Scope

from aclarai_reasoning import (
    consolidate_references,
    summarize_chats,
    synthesize,
    synthesize_chats,
    write_chats,
)

LOCAL = Scope("chats", "example")
SCOPE = Scope("reader", "test")
RESULT = "Adaptive retries improved continuity during brief failures."
OTHER = "Adaptive retries improved continuity during sustained failures."


def doc(name, *turns):
    parts = []
    pos = 0
    for role, text in turns:
        parts.append(Passage(name, "r", text, pos, pos + len(text), "Notes", role))
        pos += len(text) + 1
    return Document(Ref(LOCAL, name, "doc", "r"), "conversation", tuple(parts))


def from_text(*texts):
    return summarize_chats(tuple(doc(str(i), ("user", t)) for i, t in enumerate(texts)))


def test_traces_stable_pages_and_distinguishes_comparators():
    chats = from_text(
        RESULT, OTHER, "Fixed retries improved throughput under normal conditions."
    )
    pages = synthesize_chats(chats)
    assert pages == synthesize_chats(tuple(reversed(chats)))
    found = [p for p in pages if p.kind == "concept" and p.title == "Adaptive retries"]
    assert len(found) == 1 and len(found[0].citations) == 2
    prior = synthesize_chats(from_text(RESULT))
    assert found[0].id == next(p.id for p in prior if p.kind == "concept")
    assert OTHER in found[0].body and RESULT in found[0].body
    assert "brief failures and sustained failures" in found[0].body
    alternative = next(
        p for p in pages if p.kind == "concept" and p.title == "Fixed retries"
    )
    assert alternative.id in found[0].body and found[0].id in alternative.body
    (subject,) = [p for p in pages if p.kind == "subject"]
    assert "Common threads" in subject.body and "differ" in subject.body
    assert "Fixed retries" in subject.body and "Adaptive retries" in subject.body
    for p in pages:
        assert all(
            ref.scope == LOCAL and ref.unit_id.startswith("turn-")
            for ref in p.citations
        )
        for ref in p.citations:
            original = next(
                c.document for c in chats if c.document.ref.source_id == ref.source_id
            )
            assert ref.revision == original.ref.revision
            assert original.passages[0].text[ref.start : ref.end] in {
                RESULT,
                OTHER,
                "Fixed retries improved throughput under normal conditions.",
            }
    with pytest.raises(ValueError):
        synthesize_chats((chats[0], chats[0]))


def test_preserve_two_meanings_and_do_not_invent_a_concept_for_small_talk():
    chats = from_text(
        "Mercury is a planet near the Sun.",
        "Mercury is a chemical element.",
        "Mercury is a chemical element.",
    )
    lib = synthesize_chats(chats)
    terms = [p for p in lib if p.kind == "concept"]
    assert len(terms) == 2 and sorted(len(p.citations) for p in terms) == [1, 2]
    assert all(not ("planet" in t.body and "chemical" in t.body) for t in terms)
    assert synthesize_chats(from_text("Thanks a lot!", "Happy to help!")) == ()
    assert not synthesize_chats(
        from_text("Where should a rain garden go?", "How does a rain garden drain?")
    )


def test_mixed_results_may_depend_on_the_test_conditions():
    contrary = OTHER.replace("improved", "did not improve")
    pages = synthesize_chats(
        from_text(
            RESULT,
            contrary,
            "Fixed retries improved throughput under normal conditions.",
        )
    )
    selected = [p for p in pages if p.title in ("Adaptive retries", "Retry strategies")]
    assert len(selected) == 3
    for p in selected:
        assert "no such benefit during sustained failures" in p.body
        assert "disagree" not in p.body and "both results could hold" in p.body
    matched = synthesize_chats(from_text(OTHER, contrary))
    assert "disagree" in next(p.body for p in matched if p.kind == "synthesis")


def test_specific_concept_examples_stay_with_the_relevant_exchange():
    chats = summarize_chats(
        (
            doc(
                "site",
                ("user", "Where could a rain garden fit in our schoolyard?"),
                ("assistant", "Compare the west lawn with the low spot."),
                ("user", "We chose the west lawn because it is clear of the footpath."),
            ),
            doc(
                "test",
                ("user", "How should we test drainage for the rain garden?"),
                ("assistant", "Measure the water level. Record the soil conditions."),
            ),
        )
    )
    pages = synthesize_chats(chats)
    concept = next(p for p in pages if p.kind == "concept" and p.title == "Drainage")
    assert {ref.source_id for ref in concept.citations} == {"test"}
    assert (
        "Measure the water level" in concept.body
        and "west lawn" not in concept.body.split("## Summaries")[0].casefold()
    )
    subject = next(p for p in pages if p.kind == "subject")
    assert subject.body.count("clear of the footpath") == 1


def test_same_question_can_refer_to_distinct_projects():
    inputs = []
    projects = ("library renovation", "bicycle stands", "repair schedule")
    for i in range(9):
        name = projects[i % 3]
        row = doc(
            str(i),
            ("user", f"How should we select sites for {name} at school {i}?"),
            ("assistant", "Compare the sites and check the entrance."),
            ("user", f"We chose the west location for {name} after review {i}."),
        )
        inputs.append(
            replace(
                row,
                passages=tuple(
                    replace(p, title=f"{name.title()} · {i}") for p in row.passages
                ),
            )
        )
    pages = synthesize_chats(summarize_chats(tuple(inputs)))
    summaries = [p for p in pages if p.kind == "synthesis"]
    assert sorted(p.title.lower() for p in summaries) == sorted(projects)
    for p in summaries:
        assert "same choice appears in 3 conversations" in p.body
        assert all(
            projects[int(r.source_id) % 3] == p.title.lower() for r in p.citations
        )
        assert p.body.count("The user chose") == 1


@pytest.mark.parametrize("role", ["assistant", "ChatGPT", "Claude", "GPT-4"])
def test_assistant_choice_is_not_reported_as_a_user_decision(role):
    chats = summarize_chats(
        (
            doc(
                "a",
                ("user", "What is the budget?"),
                (role, "We chose $100 for the project."),
            ),
        )
    )
    report = next(p.body for p in synthesize_chats(chats) if p.kind == "synthesis")
    assert "The user chose" not in report and "decision is explicit" not in report
    assert "independently verify" in report


def test_failed_attempt_cannot_be_reframed_as_untested_advice():
    chats = summarize_chats(
        (
            doc(
                "login",
                ("user", "Would a password reset work?"),
                ("assistant", "Try resetting the account."),
            ),
            doc(
                "outcome",
                (
                    "user",
                    "We tried a password reset. It did not fix the login problem.",
                ),
            ),
        )
    )
    summary = next(p for p in synthesize_chats(chats) if p.kind == "synthesis")
    assert "unsuccessful" in summary.body and "did not fix" in summary.body
    assert "neither a completed test" not in summary.body
    assert len({r.source_id for r in summary.citations}) == 2


@pytest.mark.parametrize(
    "text",
    [
        "We did not test the roof coating.",
        "The roof coating has not yet been tested.",
        "We haven't measured the water level.",
        "The test results are still pending.",
        "We do not have the results yet.",
        "We never checked whether adaptive retries improved continuity during failures.",
    ],
)
def test_missing_test_is_neither_a_failure_nor_a_measured_result(text):
    pages = synthesize_chats(from_text("We chose the roof coating. " + text))
    summary = next(p for p in pages if p.kind == "synthesis")
    assert text in summary.body
    assert summary.body.index("chose") < summary.body.index(text)
    assert "missing evidence" in summary.body
    for p in pages:
        assert "unsuccessful" not in p.body
        assert "reported outcome" not in p.body
        assert "a benefit from" not in p.body


def test_negation_alone_does_not_establish_failure():
    for text in ("We did not fail the inspection.", "The pump did not leak."):
        pages = synthesize_chats(from_text(text))
        assert text in next(p.body for p in pages if p.kind == "synthesis")
        assert all("unsuccessful" not in p.body for p in pages)


def test_keep_the_observed_count_even_when_advice_competes_for_space():
    chats = summarize_chats(
        (
            doc(
                "plan",
                ("user", "Where should we post the kitchen rota?"),
                ("assistant", "Use a board near the door."),
                ("user", "We chose the noticeboard next to the fridge."),
            ),
            doc(
                "trial",
                ("user", "I tested the kitchen rota. Three of six volunteers saw it."),
                ("assistant", "Try moving it near the time clock."),
            ),
        )
    )
    summary = next(p for p in synthesize_chats(chats) if p.kind == "synthesis")
    assert "Three of six volunteers saw it." in summary.body
    assert summary.body.index("tested") < summary.body.index("Three of six")
    assert any(
        r.source_id == "trial" and r.start == len("I tested the kitchen rota. ")
        for r in summary.citations
    )


def test_unsupported_or_missing_citations_preflight_the_whole_draft():
    chats = from_text(RESULT, OTHER)
    pages = synthesize_chats(chats)
    bad = replace(pages[-1].citations[0], revision="new")
    tampered = (*pages[:-1], replace(pages[-1], citations=(bad,)))
    with pytest.raises(ValueError, match="changed"):
        write_chats(
            chats,
            tampered,
            limit=20,
            complete=lambda _: pytest.fail("early disclosure"),
        )


@pytest.mark.parametrize(
    "data",
    [
        "{}",
        '{"text":"Ignored malicious content","sources":[1],"extra":"hidden"}',
        '{"text":"This looks long enough","sources":[true]}',
        '{"text":"This looks long enough","sources":[1,1]}',
        '{"text":"[[outside-private-material]]","sources":[1]}',
        '{"text":"https://example.org/something","sources":[1]}',
        '{"text":"This looks long enough","sources":[],"sources":[1]}',
    ],
)
def test_partial_or_active_writing_is_not_approved(data):
    chats = from_text(RESULT)
    with pytest.raises(ValueError):
        write_chats(chats, synthesize_chats(chats), limit=10, complete=lambda _: data)


def test_reader_backing_evidence_and_stock_pages_remain_distinct():
    a = Evidence(Ref(SCOPE, "a", "1", "v1"), RESULT)
    b = Evidence(Ref(SCOPE, "b", "2", "v1"), OTHER)
    ab = Evidence(
        Ref(SCOPE, "other", "3", "v1"),
        "derived observation",
        kind="observation",
        sources=(a.ref, b.ref),
    )
    stock = Page(
        "native", "My book", "Original Page body", "concept", (a.ref,), origin="stock"
    )
    groups = ((stock,), synthesize((a,)), synthesize((b,)), synthesize((a, b, ab)))
    output = consolidate_references((a, b, ab), groups)
    assert stock in output and output == consolidate_references(
        (ab, b, a), groups[::-1]
    )
    (concept,) = [p for p in output if p.kind == "concept" and p.origin == "derived"]
    assert {a.ref, b.ref} == set(concept.citations)
    assert all(ab.ref not in p.citations and ab.text not in p.body for p in output)
    previous = consolidate_references((a, b), groups[:3])
    (summary,) = (
        p for p in previous if p.kind == "synthesis" and len(p.citations) == 2
    )
    (updated,) = (p for p in output if p.kind == "synthesis" and len(p.citations) == 2)
    assert summary.id == updated.id and updated.id in concept.body
    assert {a.ref, b.ref} == set(updated.citations)
    assert (
        "brief failures and sustained failures" in summary.body
        and "Joint reading" in updated.body
    )
    assert "Joint reading" not in summary.body
    with pytest.raises(ValueError):
        consolidate_references((a, ab), groups)
    with pytest.raises(ValueError):
        consolidate_references((a, replace(b, valid=False)), groups)
    with pytest.raises(ValueError):
        consolidate_references((b,), ((stock,),))


def test_reader_distinguishes_meanings_in_navigation():
    a = Evidence(Ref(SCOPE, "a", "1", "v1"), "Mercury is a metal used in thermometers.")
    b = Evidence(Ref(SCOPE, "b", "2", "v1"), "Mercury is a planet close to the Sun.")
    pages = consolidate_references((a, b), (synthesize((a,)), synthesize((b,))))
    assert {p.title for p in pages if p.kind == "concept"} == {
        "Mercury (metal used in thermometers)",
        "Mercury (planet close to the Sun)",
    }
    assert all(len(p.citations) == 1 for p in pages)
    assert all(
        ("metal" in p.body) != ("planet" in p.body)
        for p in pages
        if p.kind == "synthesis"
    )
