"""Resolve representations down to independent authorized source units."""

from graphlib import CycleError, TopologicalSorter

from aclarai_contracts import Answer, Evidence, Ref, Status


def _validated_order(evidence: tuple[Evidence, ...]) -> Answer[Evidence]:
    """Return dependencies before their consumers, or withhold the whole graph."""
    if not evidence:
        return Answer(Status.COMPLETE, reason="No evidence supplied.")
    scope = evidence[0].ref.scope
    records = {}
    for item in evidence:
        if item.ref.scope != scope or not set(scope.tags).issubset(item.tags):
            return Answer(Status.DENIED, reason="Mixed or unauthorized evidence.")
        if not item.valid:
            return Answer(Status.STALE, reason="Invalidated evidence.")
        if not item.text.strip() or (
            item.kind in {"observation", "page"} and not item.sources
        ):
            return Answer(
                Status.INCOMPLETE, reason="Evidence or backing sources missing."
            )
        if records.setdefault(item.ref.identity, item) != item:
            return Answer(Status.STALE, reason="Conflicting revisions or observations.")

    if not any(item.sources for item in records.values()):
        return Answer(Status.COMPLETE, tuple(records.values()))

    by_ref = {item.ref: item for item in records.values()}
    graph: TopologicalSorter[Ref] = TopologicalSorter()
    for ref, item in by_ref.items():
        if any(source.scope != scope for source in item.sources):
            return Answer(Status.DENIED, reason="Out-of-scope citation.")
        graph.add(ref, *item.sources)
    # The sorter includes every cited Ref, even if no supplied record
    # matches its exact revision and span. Such a lookup must fail closed.
    try:
        ordered = tuple(by_ref[ref] for ref in graph.static_order())
    except (CycleError, KeyError):
        return Answer(Status.INCOMPLETE, reason="Unresolved backing evidence.")
    return Answer(Status.COMPLETE, ordered)


def _order(item: Evidence) -> tuple[str, str]:
    return item.ref.source_id, item.ref.unit_id


def originals(evidence: tuple[Evidence, ...]) -> Answer[Evidence]:
    """Return all distinct independent source units in one validated scope."""
    resolved = _validated_order(evidence)
    if resolved.status != Status.COMPLETE or not resolved.items:
        return Answer(resolved.status, reason=resolved.reason)
    leaves = tuple(
        sorted((item for item in resolved.items if not item.sources), key=_order)
    )
    return Answer(Status.COMPLETE, leaves)


def observation_support(
    evidence: tuple[Evidence, ...],
) -> Answer[tuple[Ref, tuple[Evidence, ...]]]:
    """Pair each observation with its distinct, transitive independent sources."""
    resolved = _validated_order(evidence)
    if resolved.status != Status.COMPLETE:
        return Answer(resolved.status, reason=resolved.reason)

    observations = [item for item in resolved.items if item.kind == "observation"]
    if not observations:
        return Answer(Status.COMPLETE, reason=resolved.reason)
    # Only materialize support within the ancestry of an observation.
    needed = {item.ref for item in observations}
    for item in reversed(resolved.items):
        if item.ref in needed:
            needed.update(item.sources)

    support: dict[Ref, tuple[Evidence, ...]] = {}
    for item in resolved.items:
        if item.ref not in needed:
            continue
        if not item.sources:
            support[item.ref] = (item,)
        elif len(item.sources) == 1:
            support[item.ref] = support[item.sources[0]]
        else:
            leaves = {
                leaf.ref: leaf for source in item.sources for leaf in support[source]
            }
            support[item.ref] = tuple(sorted(leaves.values(), key=_order))
    return Answer(
        Status.COMPLETE,
        tuple(
            (item.ref, support[item.ref]) for item in sorted(observations, key=_order)
        ),
    )
