"""Compose summaries from attributed evidence, keeping claims and proposals distinct."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from aclarai_contracts import Page, Ref

from .themes import REPORT_KINDS, Point, clean, facet, joined, key, mentions


def link(identifier: str, title: str) -> str:
    return f"[[generated:{identifier}|{clean(title)}]]"


def quote(text: str, limit: int = 235) -> str:
    text = clean(text)
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return f"“{text}”"


@dataclass
class Note:
    identifier: str
    title: str
    kind: str
    blocks: list[str] = field(default_factory=list)
    refs: dict[Ref, int] = field(default_factory=dict)

    def cite(self, points: Iterable[Point]) -> str:
        indexes = dict.fromkeys(
            self.refs.setdefault(p.ref, len(self.refs) + 1) for p in points
        )
        return " ".join(f"[[cite:{n}]]" for n in indexes)

    def page(self) -> Page:
        return Page(
            self.identifier,
            self.title,
            "\n\n".join(self.blocks),
            self.kind,
            tuple(self.refs),
        )


def strongest(points: Iterable[Point], limit: int = 6) -> list[Point]:
    """Prefer corrections and conclusions. Give each source a turn before repeats."""
    weights = {
        "correction": 0,
        "gap": 1,
        "decision": 1,
        "finding": 2,
        "proposal": 3,
        "suggestion": 4,
        "account": 5,
        "reply": 6,
        "question": 7,
    }
    ordered = sorted(
        points,
        key=lambda p: (
            weights[p.kind],
            -int(bool(p.definition)),
            -int(any(c.isdigit() for c in p.text)),
            p.ref.source_id,
            -(p.ref.start or 0),
        ),
    )
    first: dict[str, Point] = {}
    extra = []
    for p in ordered:
        if p.ref.source_id in first:
            extra.append(p)
        else:
            first[p.ref.source_id] = p
    return [*first.values(), *extra][:limit]


def account(p: Point) -> str:
    """Keep the speaker, modality and scope even when rewriting a short clause."""
    text = p.text
    role = clean(p.role)
    speaker = {"user": "The user", "assistant": "The assistant"}.get(
        role.casefold(), role or "The source"
    )
    if p.kind == "decision":
        decision = re.match(
            r"^(?:we|I) (?:have )?(chose|picked|selected|adopted|decided|switched|agreed|approved|rejected|settled)\b(.*)",
            text,
            re.IGNORECASE,
        )
        if decision and not re.search(r"\b(our|we|my|I|us)\b", decision[2]):
            return f"{speaker} {decision[1].lower()}{decision[2]}"
    if p.kind == "suggestion":
        imperative = re.match(
            r"^(Measure|Record|Compare|Check|Consider|Test|Run|Take|Place|Keep|Collect|Use|Choose|Try|Set|Add|Start|Build|Write|Look)\b(.*)",
            text,
        )
        if imperative:
            verb = imperative[1].lower()
            if verb == "try":
                return f"{speaker} suggested trying this approach — {quote(text)}"
            gerund = {
                "run": "running",
                "set": "setting",
                "use": "using",
                "choose": "choosing",
            }.get(verb, verb.removesuffix("e") + "ing")
            return f"{speaker} suggested {gerund}{imperative[2]}"
    verb = {
        "question": "asked",
        "suggestion": "suggested",
        "reply": "responded",
        "proposal": "considered",
        "decision": "recorded a choice",
        "correction": "qualified the record",
        "gap": "noted",
        "finding": "reported",
        "account": "stated",
    }[p.kind]
    return f"{speaker} {verb} {quote(text)}"


def comparison(points: Iterable[Point]) -> str:
    """Use only compatible reported outcomes for a directional conclusion."""
    records = list(points)
    if any(p.contested_omission for p in records):
        return "A correction changes how the earlier account can be used. An omission has not been established."
    if any(p.kind == "correction" for p in records):
        return "A correction changes how the earlier account can be used. Check the revised statement before relying on the original conclusion."
    if any(p.kind == "gap" for p in records):
        return "The missing evidence leaves the outcome of that check open."
    reports = [
        p for p in records if p.frame and p.kind == "finding" and not p.frame.hypothesis
    ]
    trials = [p.frame for p in reports if p.frame]
    if not trials:
        return ""
    measures = list(dict.fromkeys(f.measure for f in trials))
    conditions = list(
        dict.fromkeys(f.stress if f.exposed else "baseline conditions" for f in trials)
    )
    scopes = {(f.measure, f.stress, f.exposed) for f in trials}
    if len(scopes) > 1:
        settings = list(
            dict.fromkeys(
                f"{f.phrase} for {f.measure} "
                + (f"under {f.stress}" if f.exposed else "at baseline")
                for f in trials
            )
        )
        return (
            f"The reports examine {joined(settings)}. "
            "The outcomes or conditions differ. A fair comparison would test each approach under the same conditions and measure the same outcome."
        )
    scope = f"{measures[0]} under {conditions[0]}"
    treatments = list(dict.fromkeys(f.phrase for f in trials))
    if len(treatments) > 1:
        return f"The reports cover {joined(treatments)}. A direct comparison would need matched trials of {scope}."
    directions = {f.direction for f in trials}
    if 1 in directions and -1 in directions:
        positive = _settings([p for p in reports if p.frame and p.frame.direction == 1])
        contrary = _settings(
            [p for p in reports if p.frame and p.frame.direction == -1]
        )
        if positive and contrary and set(positive).isdisjoint(contrary):
            return (
                f"The reports describe better {measures[0]} with {treatments[0]} during {joined(positive)}. "
                f"They show no such benefit during {joined(contrary)}. "
                "The conditions differ, so both results could hold."
            )
        return f"The reports disagree about the benefit for {scope}. Check the conditions and baselines before combining the results."
    if directions == {1}:
        several = len({p.ref.source_id for p in reports}) > 1
        # Keep explicit differences in the tested conditions. A reference
        # to a trial in a chat is not proof that it was independently repeated.
        qualifiers = _settings(reports)
        if len(qualifiers) >= 2:
            return (
                f"The reported benefit of {treatments[0]} for {measures[0]} spans {joined(qualifiers)}. "
                "Whether that benefit extends to other conditions remains open."
            )
        subject = "The reports" if several else "The report"
        return (
            f"{subject} {'describe' if several else 'describes'} a benefit from {treatments[0]} for {scope}. "
            "Its effect outside those conditions remains open."
        )
    return f"The reported results leave the benefit of {treatments[0]} for {scope} unresolved."


def _settings(points: list[Point]) -> list[str]:
    """Only retain explicit modifiers of the measured exposure."""
    settings = []
    for p in points:
        if not p.frame or not p.frame.exposed:
            return []
        match = re.search(
            r"\b(?:during|under|amid|despite|in|with)\s+"
            r"((?:brief|temporary|short|sustained|prolonged|recurring|intermittent|severe|mild|extended|simulated|injected)"
            r"(?: (?:simulated|injected|service|system|network))? "
            + re.escape(p.frame.stress)
            + r")\b",
            p.text,
            re.IGNORECASE,
        )
        if not match:
            return []
        settings.append(match[1].lower())
    return sorted(set(settings))


def takeaway(points: Iterable[Point]) -> str:
    """Describe how the sources fit together. Never infer agreement from frequency."""
    records = list(points)
    if result := comparison(records):
        return result
    kinds = {p.kind for p in records}
    if "decision" in kinds:
        decisions = [p for p in records if p.kind == "decision"]
        selections = {key(facet(p.text)) for p in decisions}
        sessions = {p.ref.source_id for p in decisions}
        if "" not in selections and len(selections) > 1:
            return "The exchanges record different choices. Check which one applies before acting."
        if "" not in selections and len(sessions) > 1:
            return f"The same choice appears in {len(sessions)} conversations. Repetition alone cannot establish how well it worked."
        if "finding" in kinds:
            return "The sources describe the choice and what was tried or observed. They leave open how much the choice itself affected the result."
        if "suggestion" in kinds or "proposal" in kinds:
            return "These exchanges record a choice and offer advice. They leave the outcome unconfirmed."
        return "The decision is explicit. Its effect has yet to be established by the cited material."
    if "finding" in kinds and any(
        p.kind == "finding"
        and re.search(
            r"\b(?:(?:did not|didn['’]t|failed to|unable to) "
            r"(?:work|fix|resolve|solve|pass|start|succeed|help|improve|recover|finish)"
            r"|(?:test|attempt|trial) failed|no improvement)\b",
            p.text,
            re.IGNORECASE,
        )
        for p in records
    ):
        return "The exchange reports an unsuccessful attempt. Treat any further suggestions as options to check."
    if "finding" in kinds and kinds & {"proposal", "suggestion", "reply"}:
        return "The user reports an outcome. Check the conditions of that attempt before applying the advice more widely."
    if kinds & {"proposal", "suggestion"} and "finding" not in kinds:
        return "The exchange describes a possible approach. It records neither a completed test nor a confirmed outcome."
    if "reply" in kinds and "finding" not in kinds:
        return "The answer is attributed to the assistant. The exchange does not independently verify it."
    return ""


def test_plan(points: Iterable[Point]) -> tuple[str, list[Point], str] | None:
    """Connect a proposed procedure to the immediately preceding question."""
    ordered = list(points)
    for i, p in enumerate(ordered):
        if p.kind != "question":
            continue
        found = re.search(
            r"\b(?:test|check|assess|evaluate|measure) (?:the )?([\w-]+(?: [\w-]+){0,2}?)(?= for | on | in | before | after |\?)",
            p.text,
            re.IGNORECASE,
        )
        if not found or len(found[1]) < 3:
            continue
        actions = []
        for a in ordered[i + 1 :]:
            if (
                a.ref.source_id != p.ref.source_id
                or a.kind != "suggestion"
                or (actions and a.ref.unit_id != actions[0].ref.unit_id)
            ):
                break
            if " suggested " not in account(a) or len(actions) >= 2:
                break
            actions.append(a)
        if actions:
            descriptions = [
                account(a)
                .partition(" suggested ")[2]
                .removesuffix(".")
                .removesuffix(" too")
                for a in actions
            ]
            message = (
                f"To check {found[1]}, the assistant suggested {joined(descriptions)}."
            )
            return message, [p, *actions], found[1]
    return None


def support(points: Iterable[Point], limit: int = 6) -> list[Point]:
    """Reserve space for contrary results and different types of statements."""
    items = list(points)
    ranked = strongest(items, limit=len(items))
    selected = {}
    extra = []
    for p in ranked:
        frame = p.frame
        signature = (
            p.kind,
            frame and (frame.phrase, frame.scope, frame.direction, frame.exposed),
        )
        if signature not in selected:
            selected[signature] = p
        else:
            extra.append(p)
    return [*selected.values(), *extra][:limit]


def summary(note: Note, points: tuple[Point, ...]) -> None:
    selected = support(points)
    plan = test_plan(points)
    request = next((p for p in points if p.kind == "question"), None)
    decisive = [p for p in selected if p.kind in REPORT_KINDS]
    if request and not decisive and (not plan or request != plan[1][0]):
        note.blocks.append(account(request) + " " + note.cite([request]))
    if decisive:
        # A repeated choice can have different dates or reasons. Keep the
        # wording of a representative example, and cite the remaining cases.
        same_choice = {key(facet(p.text)) for p in decisive if p.kind == "decision"}
        if len(same_choice) == 1 and "" not in same_choice:
            first = next(p for p in decisive if p.kind == "decision")
            decisive = [p for p in decisive if p == first or p.kind != "decision"]
        # Rank first, then preserve the sequence of events within each source.
        shown = decisive[:3]
        sources = list(dict.fromkeys(p.ref.source_id for p in shown))
        shown.sort(key=lambda p: (sources.index(p.ref.source_id), p.ref.start or 0))
        note.blocks.append(" ".join(account(p) + " " + note.cite([p]) for p in shown))
    if plan:
        text, evidence, _ = plan
        note.blocks.append(text + " " + note.cite(evidence))
    if not plan or not decisive:
        rest = [
            p
            for p in selected
            if p.kind != "question"
            and p.kind not in REPORT_KINDS
            and p.ref not in note.refs
        ]
        if rest:
            note.blocks.append(
                " ".join(
                    account(p) + " " + note.cite([p])
                    for p in rest[: max(1, 3 - len(decisive))]
                )
            )
    insight = takeaway(points)
    if insight:
        if (
            plan
            and any(p.kind == "decision" for p in decisive)
            and not any(p.kind in {"correction", "finding", "gap"} for p in points)
        ):
            insight = f"The choice is clear, but the proposed check leaves {plan[2]} unresolved. These exchanges give no result."
        basis = support(p for p in points if p.kind not in {"question", "account"})
        if basis:
            note.blocks.append(insight + " " + note.cite(basis))
    unlinked = [p for p in points if p.ref not in note.refs and p.kind in REPORT_KINDS]
    if unlinked:
        note.blocks.extend(["## Further reports", note.cite(unlinked)])


def context(name: str, points: Iterable[Point]) -> tuple[str, list[Point]]:
    """Prefer an explicit definition, otherwise explain usage in the source."""
    nearby = list(points)
    matches = [p for p in nearby if mentions(name, p.text)]
    defined = next(
        (p for p in matches if p.definition and key(p.term) == key(name)), None
    )
    if defined:
        return account(defined), [defined]
    plan = test_plan(nearby)
    if plan and key(plan[2]) == key(name):
        return plan[0], plan[1]
    # A named trial gives us an operation and outcome, not a general definition.
    measured = next((p for p in matches if p.frame and p.kind == "finding"), None)
    if measured and measured.frame:
        f = measured.frame
        setting = "under " + f.stress if f.exposed else "at baseline"
        return (
            f"The reports examine {f.phrase} as a way to affect {f.measure} {setting}.",
            [measured],
        )
    if matches and all(p.kind == "question" for p in matches):
        choice = next((p for p in nearby if p.kind == "decision"), None)
        concern = next(
            (
                p
                for p in matches
                if re.match(
                    r"^where (?:can|could|should|would) ", p.text, re.IGNORECASE
                )
            ),
            None,
        )
        if concern and choice:
            return (
                f"The user asked where the {name.lower()} would fit. {account(choice)}",
                [concern, choice],
            )
        if choice:
            return account(choice), [matches[0], choice]
    chosen = strongest(matches or nearby, 1)[0]
    return account(chosen), [chosen]
