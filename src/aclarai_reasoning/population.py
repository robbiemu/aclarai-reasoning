"""Transfer a population-selection mechanism only with a matching decision rule."""

import re

from aclarai_contracts import Evidence, Ref

from .frames import context_only, disputed_result, has

_ABSENT = r"absen\w*|missing|silent|non[- ]?respond\w*|unreported|offline|unreachable|(?:ceas\w*|stop\w*|quit) (?:transmitt|report|respond|send|emit|communicat|return)\w*|never (?:arriv|report|respond|ran|return|complet|submit)\w*|not (?:received|submitted|reported|present|run|started|returned)|no (?:response|report|signal|result|return|submission|data)|skipped|timed out|incomplete|outstanding|unanswered|disappear\w*|lost|unsubmitted|unavailable|timeouts?|unreturned"
_OMIT = r"omit\w*|ignor\w*|overlook\w*|discard\w*|exclude\w*|filter\w*|missed|dropp?ed|not (?:be |being )?(?:counted|included|considered|in (?:the|its) total)|left out|vanish\w*|skip\w*|outside|hidd?en|hid"
_FAVORABLE = r"green|pass\w*|success\w*|optimistic|healthy|inflated|overstat\w*|unanimous|all clear|positive|approved|clear|normal|perfect|100|high|complete|favorable|favourable|fine|ok|clean|safe|understat\w*|good|intact"
_AGGREGATE = r"depend\w*|total\w*|sum\w*|tall\w*|count\w*|judg\w*|gate\w*|calculat\w*|scor\w*|dashboard\w*|display\w*|aggregat\w*|averag\w*|review\w*|evaluat\w*|report\w*|monitor\w*|panel\w*|decision\w*|approv\w*|accept\w*|assess\w*|ratin\w*|denominator|include\w*|consider\w*|track\w*|based on|decid\w*|sign[- ]?off|readout|survey\w*|poll\w*|rollup\w*|metric\w*|summary|comput\w*|looks? at|examines?|analys\w*|checks? for"
# A decision rule needs a predicate. Names of displays, gates and reports
# can occur as background in instructions about an unrelated action.
_DECISION = r"counts?|counting|tall(?:y|ies|ied)|depends?|include\w*|consider\w*|assess\w*|track\w*|average[sd]?|aggregates?|evaluat\w*|score[sd]?|decid\w*|select\w*|accept\w*|based on|looks? at|judg\w*|use[sd]|calculat\w*|reviews?|requi\w*|denominator"
_PRESENTATION = r"badges?|icons?|labels?|captions?|layout|font\w*|typeface\w*|styles?|styling|colou?r\w*|shades?|swatches?|borders?|backgrounds?|symbols?|graphics?|highlight\w*|palette\w*|formatting|typography"
_EXCLUSION = r"(?:do(?:es)?|did|is|are|was|were) not (?:enter|contribute|participate|appear|figure|counted|included|considered)|(?:isn|aren|wasn|weren)['’]t (?:counted|included|considered)"
_RESTRICT = r"only|solely|exclusively|just|limited to|restricted to|nothing but|ignores? (?:the )?(?:rest|others)|alone"
_SUBSET = r"complet\w*|finish\w*|receive\w*|report(?:s|ed|ing)?|return\w*|arriv\w*|respon\w*|submit\w*|present|available|online|closed|provided|delivered|ran|run|execut\w*|got|emitt\w*|come in|made it|produce\w*|sent|heard from|show\w* up|recorded|registered|acknowledged|participat\w*|repl(?:ies|ied|y)|finali[zs]\w*|concluded|posted|publish\w*|filed"
_BLOCK = r"block\w*|prevent\w*|fail\w*|reject\w*|refus\w*|requir\w*|enforc\w*|halt\w*|stop\w*|mandatory|cannot|can['’]t|forbid\w*|abort\w*|impossible|den(?:y|ies|ied)|veto\w*|ensure\w*|prohibit\w*|wait\w*|validat\w*|must|disallow\w*|checks? (?:for|that)|verify|verifies|catch\w*|guard\w*|detect\w*|compares?|reconcil\w*"
_FULL = r"every\w*|all|each|last|final|full|entire|expected|complete set|roster|manifest|inventory|quorum|list|minimum"
_NEGATED = r"not|doesn['’]t|wasn['’]t|didn['’]t|isn['’]t|no longer|never (?:omits?|ignores?|excludes?)|rather than|untrue|false"
_HYPOTHETICAL = r"whether|wonder\w*|undecided|unknown|hypothesi\w*|unclear|might|should|could|would|may|will|plans?|perhaps|proposal|propos\w*|example|imagine|suppose|if|hypothetical"
_OBJECTS = {
    "check": r"checks?|tests?|jobs?|builds?|ci|pipelines?|deploy\w*|releases?|merg\w*|validation\w*|tasks?|stages?|steps?|runs?|suites?|probes?",
    "submission": r"forms?|questionnaires?|surveys?|polls?|submissions?|respondents?|participants?|reviews?|responses?|responders?|ballots?",
    "report": r"reports?|readings?|samples?|signals?|stations?|sensors?|beacons?|measurements?|messages?|packets?|data|inputs?|devices?|results?|nodes?",
}


def biased_observation(text: str) -> bool:
    """A reported false assurance needs both exclusion and an apparent success."""
    return (
        len(text) <= 4000
        and "?" not in text
        and all(has(p, text) for p in (_ABSENT, _FAVORABLE, _AGGREGATE))
        and (has(_OMIT, text) or (has(_RESTRICT, text) and has(_SUBSET, text)))
        and not has(
            _HYPOTHETICAL
            + r"|never (?:omit|ignor|exclud)\w*|retracted|debunked|not (?!counted|included|considered|received|submitted|reported|present|run|started|returned)|didn['’]t|wasn['’]t",
            text,
        )
    )


def disputes_omission(text: str) -> bool:
    """Look for a correction, an explicit inclusion, or a denial of omission."""
    if has(
        r"(?:not|never|weren['’]t|wasn['’]t|didn['’]t) (?:actually )?(?:omit|ignor|exclud|skip|discard)\w*",
        text,
    ):
        return True
    if has(
        r"correction|refut\w*|disprov\w*|retract\w*|withdraw\w*|debunk\w*|misdiagnos\w*|ruled out",
        text,
    ) and has(_AGGREGATE + "|" + _OMIT, text):
        return True
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if (
            has(_ABSENT, sentence)
            and has(
                r"includ(?:es?|ed|ing)|counted|tallied|accounted for|factored in|part of (?:the )?(?:total|denominator)",
                sentence,
            )
            and not has(_NEGATED + "|" + _RESTRICT + "|" + _OMIT, sentence)
        ):
            return True
    return False


def correction_support(items: tuple[Evidence, ...]) -> dict[Ref, Evidence]:
    """Map each affected original to one verified correction from its source.

    A retraction qualifies the whole source. An audit only qualifies records
    reporting an omission. Break ties in the same order as originals().
    """
    claims = {e.ref for e in items if biased_observation(e.text)}
    accounts = {ref.source_id for ref in claims}
    retractions: dict[str, Evidence] = {}
    audits: dict[str, Evidence] = {}
    for item in items:
        source = item.ref.source_id
        if disputed_result(item.text, item.conditions):
            selected = retractions
        elif source in accounts and disputes_omission(item.text):
            selected = audits
        else:
            continue
        if source not in selected or item.ref.unit_id < selected[source].ref.unit_id:
            selected[source] = item
    support = {}
    for item in items:
        ref = item.ref
        if ref.source_id in retractions:
            support[ref] = retractions[ref.source_id]
        elif ref in claims and ref.source_id in audits:
            support[ref] = audits[ref.source_id]
    return support


def contested_sources(items: tuple[Evidence, ...]) -> set[str]:
    """Corrections hold a related account within its original source."""
    support = correction_support(items)
    return {
        e.ref.source_id
        for e in items
        if e.ref in support and biased_observation(e.text)
    }


def confirms_membership(detail: Evidence, incidents: tuple[Evidence, ...]) -> bool:
    """Match an explicit eligibility finding to the population of a reported omission."""
    text = detail.text
    # An assessment of the decision to exclude an input differs from a
    # correction to the finding that the input was excluded in the first place.
    qualified = re.sub(
        r"\b(?:omitting|excluding|ignoring|skipping|discarding) (?:them|it) "
        r"(?:was|is) (?:incorrect|wrong)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    qualified = re.sub(
        r"\bthe expected (?=\w)", "the required ", qualified, flags=re.IGNORECASE
    )
    if (
        len(text) > 4000
        or not context_only(qualified)
        or has(_HYPOTHETICAL + "|" + _NEGATED + r"|denied|unconfirmed|ineligible", text)
        or disputes_omission(text)
    ):
        return False

    # Require the same missing/omitted object, not just the same document.
    def population(sentence):
        return set(
            re.findall(
                r"\b(?:(?:excluded|omitted|ignored|skipped)(?: (?:missing|absent|silent|unreported))?|missing|absent|silent|unreported)"
                r"\s+([\w-]+)\b",
                sentence.casefold(),
            )
        )

    objects = set().union(
        *(
            population(event.text)
            for event in incidents
            if event.ref.source_id == detail.ref.source_id
        )
    )
    return any(
        objects & population(sentence)
        and has(
            r"(?:belong(?:s|ed)? to|part of|members? of|listed (?:in|on)) "
            r"(?:the |an? )?(?:required|expected|eligible|mandatory|target)",
            sentence,
        )
        for sentence in re.split(r"[.!?|\n]", text)
    )


def exposure_risk(text: str) -> str | None:
    """Identify a restricted denominator and the kind of input to withhold."""
    if len(text) > 4000 or "?" in text:
        return None
    # A conditional policy may be followed by a factual description of its
    # denominator. Preserve negated rules but resolve explicit exclusions.
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        clause = re.sub(
            r"\b(?:" + _EXCLUSION + r")\b", "excluded", sentence, flags=re.IGNORECASE
        )
        if has(_HYPOTHETICAL + "|" + _NEGATED + "|" + _PRESENTATION, clause):
            continue
        restricted = all(
            has(pattern, clause) for pattern in (_DECISION, _RESTRICT, _SUBSET)
        )
        excluded = all(has(pattern, clause) for pattern in (_AGGREGATE, _OMIT, _ABSENT))
        if restricted or excluded:
            for label, terms in _OBJECTS.items():
                if has(terms, clause):
                    return label
    return None


def safeguard(text: str, kind: str, *, same_note: bool = False) -> bool:
    """A matching coverage rule defeats the analogy. Unclear guards also hold it."""
    related = same_note or has(_OBJECTS[kind], text)
    if not related:
        return False
    return has(_BLOCK, text) and (has(_ABSENT, text) or has(_FULL, text))
