"""Find locally supported comparisons and transfer risks. Never persist judgments."""

from collections import defaultdict
from dataclasses import dataclass

from aclarai_contracts import Evidence, Passage

from .frames import Frame, disputed_result, parse, unresolved_contrast
from .population import biased_observation, contested_sources, exposure_risk, safeguard


@dataclass(frozen=True)
class Comparison:
    evidence: tuple[Evidence, ...]
    result: Passage
    result_frame: Frame
    alternative: Passage
    alternative_frame: Frame
    primary: Passage
    primary_frame: Frame


@dataclass(frozen=True)
class Risk:
    evidence: tuple[Evidence, ...]
    decision: Passage
    item: str


def compare(
    evidence: tuple[Evidence, ...], passages: tuple[Passage, ...]
) -> tuple[Comparison, ...]:
    """Match two hypotheses on one outcome, but distinguish their trial settings."""
    unresolved = []
    hypotheses = defaultdict(list)
    trials = defaultdict(list)
    for p in passages:
        frame = parse(p.text)
        if not frame:
            unresolved.append(p.text)
            continue
        if frame.hypothesis and frame.exposed:
            hypotheses[frame.scope].append((frame, p))
        # A bare mention of the treatment and measure is not a result.
        # Keep negative trials for the counterevidence checks.
        elif frame.direction:
            trials[frame.strategy].append((frame, p))

    measured = defaultdict(list)
    disputed = {
        e.ref.source_id for e in evidence if disputed_result(e.text, e.conditions)
    }
    for e in evidence:
        if e.ref.source_id in disputed:
            unresolved.append(e.text)
            continue
        frame = parse(e.text, e.conditions)
        if frame:
            measured[frame.scope].append((frame, e))
        else:
            unresolved.append(e.text)

    result = []
    for scope, pair in hypotheses.items():
        if len(pair) != 2 or pair[0][0].strategy == pair[1][0].strategy:
            continue
        for (a, primary), (b, alternative) in (pair, pair[::-1]):
            matches = [
                (frame, e)
                for frame, e in measured[scope]
                if frame.strategy in {a.strategy, b.strategy}
            ]
            # Do not cherry-pick if another result challenges the conclusion,
            # or if the proposed comparison already has a matching trial.
            if not matches or any(
                frame.strategy != a.strategy
                or frame.direction != 1
                or not frame.exposed
                for frame, _ in matches
            ):
                continue
            if any(
                f.scope == scope and f.exposed
                for s in (a.strategy, b.strategy)
                for f, _ in trials[s]
            ):
                continue
            alternatives = [
                (frame, p)
                for frame, p in trials[b.strategy]
                if frame.stress in (a.stress, "baseline") and not frame.exposed
            ]
            if len(alternatives) != 1:
                continue
            other, baseline = alternatives[0]
            if any(
                unresolved_contrast(text, frame.strategy, frame.measure)
                for frame in (a, b, other)
                for text in unresolved
            ):
                continue
            actions = {
                f.action for f in (a, b, other, *(m[0] for m in matches)) if f.action
            }
            if len(actions) > 1:
                continue
            if other.direction != 1 or other.measure == a.measure:
                continue
            if any(
                frame.strategy == b.strategy
                and not frame.exposed
                and frame.direction < 0
                for frame, _ in measured[other.scope]
            ):
                continue
            if len({primary.path, alternative.path, baseline.path}) < 3:
                continue
            result.append(
                Comparison(
                    tuple(e for _, e in matches),
                    baseline,
                    other,
                    alternative,
                    b,
                    primary,
                    a,
                )
            )
    return tuple(result)


def risks(
    evidence: tuple[Evidence, ...], passages: tuple[Passage, ...]
) -> tuple[Risk, ...]:
    disputed = contested_sources(evidence)
    incidents = tuple(
        e
        for e in evidence
        if e.ref.source_id not in disputed and biased_observation(e.text)
    )
    if not incidents:
        return ()
    results = []
    for decision in passages:
        item = exposure_risk(decision.text)
        if not item:
            continue
        if any(
            safeguard(p.text, item, same_note=p.path == decision.path) for p in passages
        ):
            continue
        if any(safeguard(e.text, item) for e in evidence):
            continue
        results.append(Risk(incidents, decision, item))
    return tuple(results)
