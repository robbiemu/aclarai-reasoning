"""Transfer a population-selection mechanism only with a matching decision rule."""

import re
from collections.abc import Mapping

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


# Match the argument of the count or exclusion. Sharing a sentence or a
# broad category such as 'report' is insufficient. Keep modifiers in the
# name so that, for example, a backup sensor is distinct from a sensor.
_END_NAME = (
    r"is|are|was|were|have|has|had|did|do|will|would|never|not|belong\w*|"
    r"as|from|in|on|to|for|by|and|or|but|that|which|who|after|before|during|"
    r"because|when|with|outside|left|dropped|vanished|counted|included|tallied|omitted|excluded|ignored"
)
_WORD = rf"(?!(?:{_END_NAME}|the|a|an)\b)[\w-]+"
_NAME = rf"{_WORD}(?: {_WORD}){{0,3}}"
_START = (
    r"(?:^|\b(?:the|all|any|that|because|when|and|but|of|from|for|omitted|excluded) )"
)
_END = rf"(?= (?:{_END_NAME})\b|[^\w\s-]|$)"
_ABSENCE = rf"(?:{_ABSENT})"
_QUALIFIER = rf" (?:that|which|who) (?:(?:were|was|are|is) )?{_ABSENCE}"
_INPUT = rf"(?:(?:all|any) )?(?:the )?(?:{_ABSENCE} )?({_NAME})(?:{_QUALIFIER})?"
_INPUTS = rf"{_INPUT}(?: and {_INPUT}){{0,3}}"
_AUXILIARY = (
    r"(?:were|was|are|is|(?:have|has|had) (?:in fact )?been) "
    r"(?:(?:actually|also|indeed|already|properly|in fact) )?"
)
_INCLUDED = r"counted|includ(?:es?|ed|ing)|tallied|accounted for|factored in|part of (?:the )?(?:total|denominator)"
_DENIED = r"(?:not|never) (?:actually )?(?:omit|ignor|exclud|skip|discard)\w*"


def _arguments(predicate: str, *, intransitive: str = "") -> re.Pattern[str]:
    """Match named inputs on the correct side of a count or exclusion."""
    subject_verb = rf"{_AUXILIARY}(?:{predicate})"
    if intransitive:
        subject_verb += "|" + intransitive
    return re.compile(
        rf"(?:{_START}|(?=\b{_ABSENCE} ))(?P<subjects>{_INPUTS}) "
        rf"(?:{subject_verb})\b"
        rf"|\b(?:{predicate}) (?P<objects>{_INPUTS}){_END}"
    )


_COUNTING = _arguments(_INCLUDED + "|" + _DENIED)
_OMISSION = _arguments(_OMIT, intransitive=r"dropped (?:out|from)|vanish\w*")


def _affected(text: str, *, count: bool) -> set[str]:
    """Bind each named input to its own count or omission, including shared verbs."""
    names = set()
    pattern = _COUNTING if count else _OMISSION
    text = re.sub(r"\b(were|was|did)n['’]t\b", r"\1 not", text.casefold())
    for clause in re.split(
        r"(?<=[.!?;,])\s+|\s+(?:but|while|whereas|after|before)\s+",
        " ".join(text.split()),
    ):
        if count and (
            "?" in clause
            or has(
                _HYPOTHETICAL
                + r"|no|none|neither|unconfirmed|never (?:actually )?(?:counted|included|tallied)",
                clause,
            )
            or not disputes_omission(clause)
        ):
            continue
        for match in pattern.finditer(clause):
            inputs = match["subjects"] or match["objects"]
            for item in inputs.split(" and "):
                # The missing signals *from* the beacons do not constitute
                # a count of missing beacons. A denial can name its object
                # directly ("beacons were never excluded").
                if not has(_ABSENT, item) and not (count and has(_DENIED, match[0])):
                    continue
                if name := re.fullmatch(_INPUT, item):
                    names.add(name[1])
    return names


Scopes = Mapping[str, str] | None
Source = tuple[bool, str]


def source_for(ref: Ref, correction_scopes: Scopes) -> Source:
    """Use only an explicit verified join. Preserve native references everywhere."""
    if correction_scopes and ref.source_id in correction_scopes:
        return True, correction_scopes[ref.source_id]
    return False, ref.source_id


def audit_support(
    claims: tuple[Evidence, ...],
    audits: tuple[Evidence, ...],
    *,
    correction_scopes: Scopes = None,
) -> dict[Ref, Evidence]:
    """Index counts by source and named population before breaking ties."""
    if not claims or not audits:
        return {}
    index: dict[tuple[Source, str], Evidence] = {}
    for audit in audits:
        for name in _affected(audit.text, count=True):
            key = source_for(audit.ref, correction_scopes), name
            if key not in index or audit.ref.unit_id < index[key].ref.unit_id:
                index[key] = audit
    support = {}
    for claim in claims:
        source = source_for(claim.ref, correction_scopes)
        matches = (
            index[(source, name)]
            for name in _affected(claim.text, count=False)
            if (source, name) in index
        )
        if chosen := min(matches, key=lambda e: e.ref.unit_id, default=None):
            support[claim.ref] = chosen
    return support


def correction_support(
    items: tuple[Evidence, ...], *, correction_scopes: Scopes = None
) -> dict[Ref, Evidence]:
    """Select one same-population audit per claim. Retractions override the source."""
    retractions: dict[Source, Evidence] = {}
    for item in items:
        source = source_for(item.ref, correction_scopes)
        if disputed_result(item.text, item.conditions) and (
            source not in retractions
            or item.ref.unit_id < retractions[source].ref.unit_id
        ):
            retractions[source] = item
    claims = tuple(
        e
        for e in items
        if source_for(e.ref, correction_scopes) not in retractions
        and biased_observation(e.text)
    )
    accounts = {source_for(e.ref, correction_scopes) for e in claims}
    audits = tuple(
        e
        for e in items
        if source_for(e.ref, correction_scopes) in accounts
        and disputes_omission(e.text)
    )
    support = audit_support(claims, audits, correction_scopes=correction_scopes)
    for item in items:
        if retraction := retractions.get(source_for(item.ref, correction_scopes)):
            support[item.ref] = retraction
    return support


def contested_sources(
    items: tuple[Evidence, ...], *, correction_scopes: Scopes = None
) -> set[str]:
    """Conservatively withhold transfers when a count may refer to the incident.

    A generic count (e.g. devices vs stations) is reason to abstain from
    proposing edits. It is insufficient evidence to publish a correction.
    """
    claims = {e.ref for e in items if biased_observation(e.text)}
    sources = {source_for(ref, correction_scopes) for ref in claims}
    disputed = {
        source_for(e.ref, correction_scopes)
        for e in items
        if source_for(e.ref, correction_scopes) in sources
        and (disputed_result(e.text, e.conditions) or disputes_omission(e.text))
    }
    return {
        ref.source_id
        for ref in claims
        if source_for(ref, correction_scopes) in disputed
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
