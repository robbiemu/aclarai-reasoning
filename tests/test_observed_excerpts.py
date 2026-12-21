import json
import re
from itertools import permutations

import pytest
from aclarai_contracts import Evidence, Ref, Scope

from aclarai_reasoning import synthesize

SCOPE = Scope("provider", "synthetic", ("permitted",))


def records(*statements):
    return tuple(
        Evidence(
            Ref(SCOPE, "document", str(index), "1"),
            text,
            conditions,
            tags=SCOPE.tags,
        )
        for index, (text, conditions) in enumerate(statements)
    )


def observed(pages):
    block, _ = pages[0].body.split("\n\n### Interpretation\n\n")
    assert block.startswith("### Observed\n\n")
    return block.removeprefix("### Observed\n\n")


def test_measured_arms_survive_every_assignment_of_source_ids():
    statements = (
        ("The coating could explain the change.", ""),
        ("The steeper angle might account for the improvement.", ""),
        ("The feed rate was held at 30 units per minute.", ""),
        ("The uncoated chute jammed 14 times per 600 units.", "9 degrees"),
        ("The coated chute jammed 3 times per 600 units.", "15 degrees"),
    )
    for order in permutations(statements):
        items = records(*order)
        pages = synthesize(items[::-1])
        block = observed(pages)
        assert set(re.findall("“([^”]+)”", block)) == {
            f"{text} ({setting})" for text, setting in statements[-2:]
        }
        assert all(page.citations == tuple(e.ref for e in items) for page in pages)
        assert all(page.tags == SCOPE.tags for page in pages)


@pytest.mark.parametrize(
    "first, second",
    [
        ("Nine trays produced 12/80 sprouts.", "Ten trays produced 4/90 sprouts."),
        ("8 of 50 shells cracked.", "Only 2 out of 70 shells cracked."),
        ("Signal loss was 0.8%.", "Signal loss was 1.6%."),
        ("The gauge recorded 1.7 mm.", "The gauge recorded 0.4 mm."),
    ],
)
def test_both_paths_quote_only_reports_with_their_own_conditions(first, second):
    items = records(
        ("We predict a decrease to 1 in 90.", ""),
        ("Temperature stayed constant at 21 degrees.", ""),
        ("The rate fell to 1%.", "planned simulation"),
        (first, "north bench"),
        (second, "south bench"),
    )

    def model(prompt):
        payload = json.loads(prompt.splitlines()[-1])
        assert payload == [
            {"index": i, "text": e.text, "conditions": e.conditions}
            for i, e in enumerate(items)
        ]
        return json.dumps(
            {
                "evidence": list(range(len(items))),
                "interpretation": "Placement could affect the readout.",
                "uncertainty": "The instruments may differ.",
                "test": "Exchange instruments and repeat.",
            }
        )

    local = synthesize(items)
    inferred = synthesize(items, model=model)
    assert observed(local) == observed(inferred)
    assert re.findall("“([^”]+)”", observed(local)) == [
        f"{first} (north bench)",
        f"{second} (south bench)",
    ]
    assert [p.id for p in local] == [p.id for p in inferred]
    assert all(p.citations == tuple(e.ref for e in items) for p in inferred)


@pytest.mark.parametrize(
    "statements",
    [
        ("We plan to test 240 samples.", "We will repeat at 10 degrees."),
        ("Compare the two routes.", "Measure fuel use over 90 km."),
        ("Friction could explain the stalls.", "Would a thinner oil help?"),
        ("The proposed trial targets a 4% reduction.", "No results yet."),
        ("Wind is a possible explanation.", "No measurements have been recorded."),
    ],
)
def test_proposals_are_source_statements_not_observed_results(statements):
    items = records(*((text, "") for text in statements))
    pages = synthesize(items)
    block, _ = pages[0].body.split("\n\n### Interpretation\n\n")
    assert block.startswith("### Source statements\n\n")
    assert set(re.findall("“([^”]+)”", block)) == set(statements)
    assert "### Observed" not in pages[0].body


def test_one_measurement_does_not_gain_a_projected_comparator():
    items = records(
        ("A second pass should reduce the count to 7 per 100.", ""),
        ("On the first pass 19 per 100 failed.", "morning shift"),
    )
    assert observed(synthesize(items)) == (
        "“On the first pass 19 per 100 failed. (morning shift)”"
    )


def test_long_measurement_keeps_its_denominator_and_setting():
    text = (
        "Calibration was checked. " * 14
        + "The meter recorded 6 leaks per 1,200 cycles."
    )
    assert observed(synthesize(records((text, "under vacuum")))) == (
        f"“{text} (under vacuum)”"
    )


def test_contrary_and_omission_evidence_keep_priority_over_numeric_results():
    items = records(
        ("The first batch scored 87%.", ""),
        ("The second batch scored 98%.", ""),
        ("Manual sampling did not reduce waste during heat.", ""),
        ("The poll looked unanimous because it ignored missing ballots.", ""),
    )
    block = observed(synthesize(items))
    assert block.startswith(f"“{items[3].text}” “{items[2].text}”")


def test_qualified_correction_remains_visible_without_asserting_a_result():
    items = records(
        ("The first batch scored 87%.", ""),
        ("The second batch scored 98%.", ""),
        ("The audit suggests those readings were unreliable.", ""),
    )
    block, _ = synthesize(items)[0].body.split("\n\n### Interpretation\n\n")
    assert block.startswith(f"### Source statements\n\n“{items[2].text}”")
