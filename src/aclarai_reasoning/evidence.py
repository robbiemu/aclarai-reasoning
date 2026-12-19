"""Resolve representations down to independent authorized source units."""

from aclarai_contracts import Answer, Evidence, Status


def originals(evidence: tuple[Evidence, ...]) -> Answer[Evidence]:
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

    # Take a topological pass. Missing backing records, cycles and wrong
    # revisions must not turn an observation into an independent source.
    leaves = tuple(
        sorted(
            (item for item in records.values() if not item.sources),
            key=lambda e: (e.ref.source_id, e.ref.unit_id),
        )
    )
    done = {item.ref for item in leaves}
    pending = [item for item in records.values() if item.sources]
    while pending:
        previous = len(done)
        for item in pending:
            if any(ref.scope != scope for ref in item.sources):
                return Answer(Status.DENIED, reason="Out-of-scope citation.")
            if all(ref in done for ref in item.sources):
                done.add(item.ref)
        if len(done) == previous:
            return Answer(Status.INCOMPLETE, reason="Unresolved backing evidence.")
        pending = [item for item in pending if item.ref not in done]
    return Answer(Status.COMPLETE, leaves)
