"""Build one readable collection from verified reader groups without merging their evidence."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace

from aclarai_contracts import Evidence, Page, Ref, Status

from .evidence import originals
from .frames import disputed_result
from .population import Scopes, correction_support, source_for
from .synthesis import _CONFLICT, _OMISSION_REVISION, refresh_omission_group
from .themes import Point, facet, identity, key, point
from .writing import comparison, context, link, quote, strongest


@dataclass
class _Group:
    synthesis: Page
    topic: Page
    subject: Page
    concept: Page | None
    points: tuple[Point, ...]


def _unique(groups: list[_Group]) -> tuple[Point, ...]:
    # An observation and its sources can refer to the same record. Every leaf
    # counts once even when the observation has a different wording or ID.
    points: dict[Ref, Point] = {}
    for group in groups:
        for p in group.points:
            # In a merged overview retain the qualification even if a second
            # observation also cites the audit as a standalone finding.
            if p.ref not in points or p.contested_omission:
                points[p.ref] = p
    return tuple(points.values())


def _page(
    kind: str, code: str, title: str, blocks: list[str], points: tuple[Point, ...]
) -> Page:
    tags = tuple(sorted({t for p in points for t in p.evidence.tags}))
    return Page(
        code, title, "\n\n".join(blocks), kind, tuple(p.ref for p in points), tags
    )


def _qualify_partial(group: _Group, corrections: dict[Ref, Point]) -> _Group:
    """A joint observation can omit a retraction or a correcting audit.

    Cite each applicable correction once, in stable source and unit order.
    The private group, including its original support and links, stays intact.
    """
    refs = set(group.synthesis.citations)
    applicable = {
        corrections[ref].ref: corrections[ref] for ref in refs if ref in corrections
    }
    if not applicable:
        return group
    # The audit only acts as a correction in a group citing its claim.
    points = tuple(applicable.get(p.ref, p) for p in group.points)
    missing = tuple(
        sorted(
            (p for ref, p in applicable.items() if ref not in refs),
            key=lambda p: (p.ref.source_id, p.ref.unit_id),
        )
    )
    if not missing:
        return replace(group, points=points)
    points += missing
    warning = comparison(applicable.values())
    check = "Check the original observations against the correction before combining results."
    subject = link(group.subject.id, group.subject.title)
    question = link(group.topic.id, group.topic.title)
    source = group.synthesis
    topic = group.topic
    return replace(
        group,
        points=points,
        synthesis=_page(
            "synthesis",
            source.id,
            source.title,
            [
                "### Interpretation",
                warning,
                "### Proposed test",
                check,
                f"{subject} · {question}",
            ],
            points,
        ),
        topic=_page(
            "topic",
            topic.id,
            topic.title,
            [warning, f"**Pending test** — {check}", link(source.id, "Evidence")],
            points,
        ),
    )


def _name(group: _Group) -> str:
    # A negative outcome is still evidence about the same intervention.
    # Generic labels such as "Competing explanations" describe the judgment.
    terms = {p.term for p in group.points if p.frame and p.term}
    if len(terms) == 1:
        return next(iter(terms))
    choices = {facet(p.text) for p in group.points if p.kind == "decision"}
    if len(choices) == 1 and "" not in choices:
        return next(iter(choices))
    return group.concept.title if group.concept else group.subject.title


def _links(items: list[tuple[str, str]]) -> str:
    return " · ".join(dict.fromkeys(link(code, name) for code, name in items))


def _examples(groups: list[_Group], points: tuple[Point, ...]) -> str:
    # Prefer the smallest direct source rather than a larger derived group.
    links = {}
    for group in sorted(groups, key=lambda g: len(g.points), reverse=True):
        for p in group.points:
            links[p.ref] = link(group.synthesis.id, "Evidence")
    return "\n".join(f"- {quote(p.text)} {links[p.ref]}" for p in strongest(points, 5))


def _basis(group: _Group) -> str:
    """Keep reviewed readings in the synthesis while drawing on its interpretation."""
    body = group.synthesis.body
    _, sep, after = body.partition("### Interpretation\n\n")
    if not sep:
        return quote(group.points[0].text)
    return after.split("\n\n", 1)[0]


def _reading(groups: list[_Group], points: tuple[Point, ...]) -> str:
    if len(points) > 1 and (result := comparison(points)):
        return result
    return _basis(max(groups, key=lambda group: len(group.points)))


def _subject_title(group: _Group) -> str:
    actions = {p.frame.action for p in group.points if p.frame and p.frame.action}
    if actions == {"retry"}:
        return "Retry strategies"
    return group.subject.title


def _definition(group: _Group) -> str:
    if not group.concept:
        return ""
    for p in group.points:
        if p.definition and key(p.term) == key(group.concept.title):
            return key(p.definition)
    return ""


def _comparison_summaries(concepts, aliases, correction_scopes) -> dict[str, Page]:
    """Compare directly supported findings even before a reader joins the sources.

    When the reader supplies the same neighborhood, use its complete reading
    under the same summary ID. Per-source readings retain their original IDs.
    """
    summaries = {}
    for cid, groups in concepts.items():
        direct = [
            g
            for g in groups
            if len({source_for(p.ref, correction_scopes) for p in g.points}) == 1
        ]
        points = _unique(direct)
        if (
            len({source_for(p.ref, correction_scopes) for p in points}) < 2
            or not all(p.frame and p.kind == "finding" for p in points)
            or len({key(p.term) for p in points}) != 1
            or not all(p.term for p in points)
            or {p.ref for p in points} != {p.ref for p in _unique(groups)}
        ):
            continue
        reading = comparison(points)
        if not reading:
            continue
        name = _name(groups[0])
        code = identity("summary", cid)
        title = name + " across sources"
        blocks = [
            reading,
            "## Reports",
            _examples(direct, points),
            "## Related pages",
            _links([(cid, name), *(aliases[g.subject.id] for g in groups)]),
        ]
        joint = next(
            (g for g in groups if {p.ref for p in g.points} == {p.ref for p in points}),
            None,
        )
        if joint is not None:
            aliases[joint.synthesis.id] = (code, title)
            joint.synthesis = replace(
                joint.synthesis,
                id=code,
                title=title,
                body="\n\n".join(
                    [*blocks[:3], "## Joint reading", joint.synthesis.body]
                ),
            )
        else:
            summaries[cid] = _page("synthesis", code, title, blocks, points)
    return summaries


def consolidate_references(
    evidence: tuple[Evidence, ...],
    groups: tuple[tuple[Page, ...], ...],
    *,
    correction_scopes: Scopes = None,
) -> tuple[Page, ...]:
    """Compose canonical higher tiers, leaving stock Pages and source synopses addressable.

    Inputs are *unresolved* groups produced by synthesize over one verified
    inventory. Output targets still use generated IDs. The host must resolve
    and check the entire collection before replacing the public view.
    """
    verified = originals(evidence)
    if verified.status != Status.COMPLETE:
        raise ValueError("incomplete reference inventory")
    by_ref = {e.ref: point(e) for e in verified.items}
    support = correction_support(verified.items, correction_scopes=correction_scopes)
    qualified: dict[Ref, Point] = {}
    for e in support.values():
        if e.ref in qualified:
            continue
        # point() handles explicit retractions. A counting statement needs
        # the omitted claim as context before we can label it a correction.
        original = by_ref[e.ref]
        qualified[e.ref] = (
            original
            if disputed_result(e.text, e.conditions)
            else replace(original, kind="correction", contested_omission=True)
        )
    corrections = {ref: qualified[e.ref] for ref, e in support.items()}
    records = {e.ref for e in evidence}
    output = []
    analyses = []
    definitions: defaultdict[str, set[str]] = defaultdict(set)
    for group in groups:
        if len(group) == 1 and group[0].origin == "stock":
            if not group[0].citations or not set(group[0].citations) <= records:
                raise ValueError("unverified native Page citations")
            output.extend(group)
            continue
        kinds = {p.kind: p for p in group}
        if (
            len(kinds) != len(group)
            or not {"synthesis", "topic", "subject"} <= kinds.keys()
            or kinds.keys() - {"synthesis", "topic", "subject", "concept"}
        ):
            raise ValueError("incomplete reference group")
        refs = kinds["synthesis"].citations
        if (
            not refs
            or any(r not in by_ref for r in refs)
            or any(p.origin != "derived" or p.citations != refs for p in group)
        ):
            raise ValueError("inconsistent source citations")
        # A prior release could store a false conflict inside a group that
        # already cited an unrelated audit. The combined cache refresh must
        # repair this too, without touching the pinned private group.
        # Pre-upgrade groups can already cite both halves of a correction
        # without interpreting them together. Refresh only the public view.
        cited = set(refs)
        joined_correction = correction_scopes and any(
            ref in support
            and support[ref].ref.source_id != ref.source_id
            and support[ref].ref in cited
            for ref in refs
        )
        if (kinds["subject"].title == _CONFLICT or joined_correction) and (
            kinds["synthesis"].revision != _OMISSION_REVISION
        ):
            refreshed = refresh_omission_group(
                kinds["synthesis"],
                tuple(by_ref[r].evidence for r in refs),
                correction_scopes=correction_scopes,
            )
            kinds = {p.kind: p for p in refreshed}
        item = _Group(
            kinds["synthesis"],
            kinds["topic"],
            kinds["subject"],
            kinds.get("concept"),
            tuple(by_ref[r] for r in refs),
        )
        item = _qualify_partial(item, corrections)
        analyses.append(item)
        if desc := _definition(item):
            definitions[key(_name(item))].add(desc)

    subjects: defaultdict[str, list[_Group]] = defaultdict(list)
    concepts: defaultdict[str, list[_Group]] = defaultdict(list)
    topics: defaultdict[str, list[_Group]] = defaultdict(list)
    aliases: dict[str, tuple[str, str]] = {}
    labels: dict[str, str] = {}
    for g in sorted(analyses, key=lambda g: g.synthesis.id):
        name = _name(g)
        # An unresolved homonym must never overwrite a second, incompatible
        # definition. Ask for a sense by keeping the original contexts separate.
        disambiguator = ""
        suffix = ""
        if len(definitions[key(name)]) > 1:
            disambiguator = _definition(g) or g.synthesis.id
            sense = next(
                (p.definition for p in g.points if key(p.definition) == disambiguator),
                "meaning unresolved",
            )
            suffix = " (" + sense + ")"
        subject = _subject_title(g)
        sid = identity("subject", subject, disambiguator)
        subjects[sid].append(g)
        aliases[g.subject.id] = (sid, subject + suffix)
        tid = identity("topic", sid, g.topic.title)
        topics[tid].append(g)
        aliases[g.topic.id] = (tid, g.topic.title)
        if g.concept:
            cid = identity("concept", name, disambiguator)
            labels[cid] = name + suffix
            aliases[g.concept.id] = (cid, labels[cid])
            concepts[cid].append(g)

    comparisons = _comparison_summaries(concepts, aliases, correction_scopes)
    output.extend(comparisons.values())

    def redirect(match: re.Match[str]) -> str:
        target = aliases.get(match[1])
        return link(*target) if target else match[0]

    for g in analyses:
        body = re.sub(
            r"\[\[generated:([^|\]]+)\|[^\]]*\]\]", redirect, g.synthesis.body
        )
        if g.concept:
            body += "\n\nRelated concept — " + link(*aliases[g.concept.id])
        output.append(replace(g.synthesis, body=body))

    related: defaultdict[str, dict[str, str]] = defaultdict(dict)
    for sid, members in subjects.items():
        entries: defaultdict[str, list[_Group]] = defaultdict(list)
        for g in members:
            if g.concept:
                cid, name = aliases[g.concept.id]
                related[sid][cid] = name
                entries[cid].append(g)
        title = aliases[members[0].subject.id][1]
        points = _unique(members)
        blocks = [_reading(members, points)]
        if entries:
            lines = []
            for cid, items in entries.items():
                name = related[sid][cid]
                text, _ = context(_name(items[0]), _unique(items))
                lines.append(f"- {link(cid, name)} — {text}")
            blocks += ["## Included concepts", "\n".join(lines)]
        blocks.append("## Common threads")
        if len(entries) > 1:
            blocks.extend(
                link(cid, related[sid][cid]) + " — " + _reading(items, _unique(items))
                for cid, items in entries.items()
            )
        else:
            blocks.append(_examples(members, points))
        blocks += ["## Open questions", _links([aliases[g.topic.id] for g in members])]
        output.append(_page("subject", sid, title, blocks, points))

    for cid, members in concepts.items():
        name = _name(members[0])
        points = _unique(members)
        lead, _ = context(name, points)
        blocks = [
            lead,
            _reading(members, points),
            "## Examples",
            _examples(members, points),
        ]
        parents = [aliases[g.subject.id] for g in members]
        siblings = [
            (code, title)
            for sid, _ in parents
            for code, title in related[sid].items()
            if code != cid
        ]
        if siblings:
            blocks += ["## See also", _links(siblings)]
        blocks += ["## Subjects", _links(parents)]
        overview = [
            (g.synthesis.id, g.synthesis.title) for g in members if len(g.points) > 1
        ]
        if cid in comparisons:
            merged = comparisons[cid]
            overview.insert(0, (merged.id, merged.title))
        if overview:
            blocks += [
                "## Combined evidence",
                _links(overview),
            ]
        output.append(_page("concept", cid, labels[cid], blocks, points))

    for tid, members in topics.items():
        base = members[0].topic
        points = _unique(members)
        if len(members) == 1:
            body = re.sub(r"\[\[generated:([^|\]]+)\|[^\]]*\]\]", redirect, base.body)
            output.append(replace(base, id=tid, body=body))
        else:
            blocks = [_reading(members, points), "## What to check"]
            tests = dict.fromkeys(
                g.topic.body.split("**Pending test** — ", 1)[-1].split("\n\n", 1)[0]
                for g in members
            )
            blocks.extend(tests)
            blocks += [
                "## Evidence",
                _examples(members, points),
                link(*aliases[members[0].subject.id]),
            ]
            output.append(_page("topic", tid, base.title, blocks, points))
    if len({(p.origin, p.id) for p in output}) != len(output):
        raise ValueError("duplicate reference identity")
    return tuple(sorted(output, key=lambda p: (p.origin, p.id)))
