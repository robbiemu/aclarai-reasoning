"""Build a collection of linked, attributed summaries and one page per resolved term."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from aclarai_contracts import ChatDigest, Page, Ref

from .themes import (
    Discussion,
    Point,
    clean,
    discussions,
    identity,
    joined,
    key,
    mentions,
)
from .writing import (
    Note,
    account,
    comparison,
    context,
    link,
    quote,
    strongest,
    summary,
    support,
    takeaway,
    test_plan,
)


def _points(groups: Iterable[Discussion]) -> tuple[Point, ...]:
    return tuple({p.ref: p for group in groups for p in group.points}.values())


def _summary_id(group: Discussion) -> str:
    if group.concepts and key(group.name) == key(group.concepts[0]):
        return identity("summary", group.name)
    return identity("summary", group.name, group.points[0].ref.source_id)


def _summary_link(group: Discussion) -> str:
    return link(_summary_id(group), group.name)


def _reference(kind: str, name: str) -> str:
    return link(identity(kind, name), name)


def _links(kind: str, names: Iterable[str]) -> str:
    return " · ".join(dict.fromkeys(_reference(kind, name) for name in names))


def _about(name: str, groups: list[Discussion]) -> tuple[Point, ...]:
    """Keep a narrower concept tied to the turns that actually discuss it."""
    relevant: dict[Ref, Point] = {}
    for group in groups:
        if key(name) == key(group.name):
            relevant.update((p.ref, p) for p in group.points)
            continue
        # A question can name a test without the answer repeating the name.
        # Follow that exchange within its own conversation only.
        question = None
        for p in group.points:
            if question and (
                question.ref.source_id != p.ref.source_id or p.kind == "question"
            ):
                question = None
            if mentions(name, p.text):
                relevant[p.ref] = p
                if p.kind == "question":
                    question = p
            elif question and p.kind in {
                "reply",
                "suggestion",
                "correction",
                "gap",
                "finding",
            }:
                relevant[p.ref] = p
            else:
                question = None
    return tuple(relevant.values())


def _concept(name: str, groups: list[Discussion], siblings: Iterable[str]) -> Page:
    points = _about(name, groups)
    note = Note(identity("concept", name), name, "concept")
    lead, basis = context(name, points)
    note.blocks.append(lead + " " + note.cite(basis))
    detail = [p for p in points if mentions(name, p.text) and p not in basis]
    examples = (
        strongest(detail, 4)
        or strongest([p for p in points if p.kind != "question"], 3)
        or basis
    )
    if any(p.frame and p.kind == "finding" for p in points):
        examples = strongest([p for p in points if p.frame and p.kind == "finding"], 5)

    note.blocks.extend(
        [
            "## Examples",
            "\n".join(
                f"- {clean(p.role)} · {quote(p.text)} {note.cite([p])}"
                for p in examples
            ),
        ]
    )
    if insight := takeaway(points):
        note.blocks.extend(["## Scope", insight + " " + note.cite(support(points, 5))])
    note.blocks.extend(["## Summaries", " · ".join(_summary_link(g) for g in groups)])
    others_by_name = [c for c in siblings if key(c) != key(name)]
    if others_by_name:
        note.blocks.extend(["## See also", _links("concept", others_by_name)])
    note.blocks.extend(["## Subjects", _links("subject", (g.subject for g in groups))])
    return note.page()


def _subject(name: str, groups: list[Discussion]) -> Page:
    points = _points(groups)
    note = Note(identity("subject", name), name, "subject")
    members: defaultdict[str, list[Discussion]] = defaultdict(list)
    for group in groups:
        for term in group.concepts:
            members[term].append(group)
    best = strongest(points, 1)[0]
    focus = next((p for p in points if p.kind == "question"), None)
    choice = next((p for p in points if p.kind == "decision"), None)
    plan = test_plan(points)
    if choice and plan:
        note.blocks.append(
            f"Two questions connect these exchanges. What was decided, and how could {plan[2]} be checked? "
            + note.cite([choice, *plan[1]])
        )
    elif focus:
        note.blocks.append(account(focus) + " " + note.cite([focus]))
    elif len(groups) > 1 and all(
        any(p.frame and p.kind == "finding" for p in g.points) for g in groups
    ):
        note.blocks.append(
            f"The reports examine {joined(g.name for g in groups)}. The outcome and the test conditions matter when comparing their findings. "
            + note.cite(strongest(g.points, 1)[0] for g in groups)
        )
    else:
        note.blocks.append(account(best) + " " + note.cite([best]))
    note.blocks.append("## Included concepts")
    blurbs = []
    for term, related in members.items():
        if (
            plan
            and choice
            and focus
            and key(term) == key(name)
            and mentions(term, focus.text)
        ):
            text, example = account(focus), [focus]
        else:
            local = _about(term, related)
            if len(groups) > 1 and (description := comparison(local)):
                text, example = description, support(local, 5)
            else:
                text, example = context(term, local)
        blurbs.append(
            "- " + _reference("concept", term) + " — " + text + " " + note.cite(example)
        )
    note.blocks.append("\n".join(blurbs))
    note.blocks.append("## Common threads")
    insight = takeaway(points)
    if insight:
        note.blocks.append(insight + " " + note.cite(support(points, 5)))
    else:
        for group in groups:
            sample = strongest(group.points, 1)[0]
            note.blocks.append(
                _summary_link(group)
                + " — "
                + account(sample)
                + " "
                + note.cite([sample])
            )
    note.blocks.extend(
        ["## Read the summaries", " · ".join(_summary_link(g) for g in groups)]
    )
    return note.page()


def synthesize_chats(chats: tuple[ChatDigest, ...]) -> tuple[Page, ...]:
    """Write Tier 2 and 3 from the underlying attributed conversations.

    The caller resolves generated links and one-based citation indexes against
    this exact set of pages and the same conversation revisions. No model, bank
    or graph is required. The digest's clipped highlights never replace a turn.
    """
    if not chats:
        return ()
    scope = chats[0].document.ref.scope
    if (
        scope.provider != "chats"
        or scope.tags
        or any(c.document.ref.scope != scope for c in chats)
        or len({c.document.ref.source_id for c in chats}) != len(chats)
    ):
        raise ValueError("expected distinct chats in one local scope")
    groups = tuple(discussions(chats))
    concepts: defaultdict[str, list[Discussion]] = defaultdict(list)
    subjects: defaultdict[str, list[Discussion]] = defaultdict(list)
    pages = []
    for group in groups:
        note = Note(_summary_id(group), group.name, "synthesis")
        summary(note, group.points)
        if not note.refs:
            continue
        if group.concepts:
            note.blocks.extend(
                ["## Related concepts", _links("concept", group.concepts)]
            )
            note.blocks.extend(["## Subject", _reference("subject", group.subject)])
            subjects[key(group.subject)].append(group)
            for term in group.concepts:
                concepts[key(term)].append(group)
        pages.append(note.page())
    for code, linked in sorted(concepts.items()):
        term = next(c for c in linked[0].concepts if key(c) == code)
        siblings = (
            c
            for subject in dict.fromkeys(key(g.subject) for g in linked)
            for related in subjects[subject]
            for c in related.concepts
        )
        pages.append(_concept(term, linked, siblings))
    for _, linked in sorted(subjects.items()):
        pages.append(_subject(linked[0].subject, linked))
    if len({p.id for p in pages}) != len(pages):
        raise ValueError("ambiguous discussion identity")
    return tuple(pages)
