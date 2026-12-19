"""Conservative English evidence frames for local comparison.

A comparison requires a measured outcome and explicit exposure (or exclusion)
on each side. Treatments, measures and perturbations vary independently.
Surface resemblance never confers a reviewed relationship.
"""

import re
from dataclasses import dataclass

# Each entry has canonical prose followed by surface forms. Overlapping or
# multiple readings are ambiguous, so the parser declines to pick a winner.
_MEASURES = {
    "continuity": r"continuity|availability|uptime|uninterrupted(?: service)?|service (?:remained|stayed) (?:up|online)|kept (?:the )?service (?:running|available|online)|(?:avoid|prevent)\w* (?:interruptions|downtime)",
    "throughput": r"throughput|bandwidth|(?:transactions?|requests?|jobs?|operations?|items?|messages?|units?|work|calls?|records?|packets?|tasks?|orders?) (?:a |every |per |/ ?|each )(?:unit time|second|minute|hour|day|sec|s|min)|(?:rps|qps|tps)|(?:processing|completion|transfer|request|transaction|output|job|work|packet|event|service|handling) rate|(?:process|finish|mov|handl|complet|serv|deliver|transfer)\w* (?:more|fewer) (?:requests|jobs|orders|units|calls|transactions|tasks|items|work|packets)",
    "latency": r"latency|response time|delay|wait time",
    "accuracy": r"accuracy|precision|correctness",
    "cost": r"costs?|expenditure|spending|expenses?",
    "yield": r"yield|harvest|crop production",
    "efficiency": r"efficiency|utilization",
    "energy use": r"(?:power|energy|fuel) (?:consumption|usage|use)",
    "safety": r"safety|protection",
    "retention": r"retention|persistence",
    "spoilage": r"spoilage|waste",
}
_LOWER_BETTER = {"cost", "energy use", "latency", "spoilage"}
_STRESSES = {
    "failures": r"faults?|fail(?:ure|over)s?|outages?|disruptions?|interruptions?|blackouts?|downtime|breakdowns?|errors?|crashes|disconnects?|malfunctions?|service drops?|packet loss|chaos|(?:a |the )?\w+ (?:fails?|goes down)",
    "drought": r"droughts?|water shortages?|dry (?:weather|periods?|spells?)",
    "peak load": r"peak (?:load|traffic|demand)|(?:traffic|load|demand) (?:bursts?|spikes?|surges?)|overload",
    "heat": r"heat(?: waves?)?|high temperatures?",
    "noise": r"noise|noisy (?:inputs?|data)",
}
_STRATEGIES = {
    "variable": r"adaptive|adapting|dynamic|adjustable|self[- ]tuning|variable|feedback[- ](?:driven|based)|back[- ]?off|load[- ]sensitive|exponential|responsive",
    "constant": r"fixed|periodic|static|regular(?:ly)?|constant|predictable|steady|rigid|unchanging|invariant|uniform(?:ly)?|equal(?:ly)?(?:[- ]spaced)?|even(?:ly)?[- ](?:timed|spaced)|clockwork|preset|predetermined|at (?:the )?same (?:intervals?|rate|cadence)|every \d+ (?:seconds?|minutes?|hours?|ms)",
    "manual": r"manual(?:ly)?|human[- ]operated",
    "automated": r"automated|automatic(?:ally)?|robotic",
    "serial": r"serial|sequential|one at a time",
    "parallel": r"parallel|concurrent|simultaneous",
}

_DISPUTED = r"invalid\w*|cancell?ed|withdraw\w*|withdrew|rescinded|recant\w*|disavow\w*|retract\w*|disput\w*|inaccurate|unreliable|refut\w*|disprov\w*|debunk\w*|untrue|fabricated|reversed"
_NEGATIVE = (
    _DISPUTED
    + r"|not|never|neither|no|couldn['’]t|didn['’]t|failed to|worse|inferior|lost|underperform\w*|hurt|degraded|ineffective|contradict\w*"
)
_SPECULATIVE = r"might|may|would|could|should|can|if|hypothesi[sz]\w*|expect\w*|plan\w*|promise\w*|predict\w*|uncertain|unknown|inconclusive|unclear|unconfirmed|suggest\w*|propos\w*|aim\w*|theor\w*|whether|will|perhaps|possibly|potential\w*|likely|assum\w*|designed to"
_BENEFIT = r"improv\w*|better|benefit\w*|preserv\w*|maintain\w*|sustain\w*|favou?r(?:ed|s)?|outperform\w*|beat|won|superior|excel\w*|lead|led|best|held|kept|stayed|remained|prevent\w*|avoid\w*"
_HIGH = r"higher|more|greater|boost\w*|increas\w*|rais\w*|fastest|faster|maximi[sz]\w*|gain\w*|exceed\w*|outpac\w*|doubl\w*|rose|lifted"
_LOW = r"lower\w*|less|fewer|reduc\w*|decreas\w*|cut|slower|fell|minimi[sz]\w*|halved"
_EXCLUDED = r"(?:with(?:out| no)|no|zero|never|without any|did not|didn['’]t|in the absence of|free of|absent|excluding|disabled|turned off|not)(?: [\w-]+){0,3} $"
_EXCLUDED_AFTER = r"^[- ](?:free|off|disabled|absent|excluded|switched off|turned off|(?:were|was|had been) (?:not|never|disabled|absent)|did not|didn['’]t|weren['’]t|wasn['’]t)"
_NORMAL = r"healthy|normal operation|normal conditions|nominal conditions|clean run|steady[- ]state|ideal conditions"


def has(pattern: str, text: str) -> bool:
    return re.search(r"\b(?:" + pattern + r")\b", text, re.IGNORECASE) is not None


def _matches(words: dict[str, str], text: str) -> dict[str, re.Match]:
    return {
        name: m
        for name, pattern in words.items()
        if (m := re.search(r"\b(?:" + pattern + r")\b", text, re.IGNORECASE))
    }


def _exposure(text: str) -> tuple[str, bool, str] | None:
    """Return perturbation, presence and text with exclusion clause removed."""
    found = _matches(_STRESSES, text)
    if not found and has(_NORMAL, text):
        return "baseline", False, text
    if len(found) != 1:
        return None
    key, match = next(iter(found.items()))
    before, after = text[: match.start()], text[match.end() :]
    # Distinguish the absence of a perturbation from missing telemetry.
    if re.match(
        r"^[- ](?:rates?|logs?|reports?|data|metrics?|statistics|counters?|counts?|records?|measurements?|history|telemetry)\b",
        after,
    ):
        return None
    left = re.search(r"\b" + _EXCLUDED, before)
    right = re.search(_EXCLUDED_AFTER + r"\b", after)
    if left or right:
        if has(
            r"record\w*|measur\w*|logg\w*|report\w*|monitor\w*|count\w*|track\w*",
            (left.group() if left else "") + after.split(".")[0],
        ):
            return None
        if left:
            before = before[: left.start()]
        if right:
            after = after[right.end() :]
        return key, False, before + " " + after
    if has(
        r"inject\w*|simulat\w*|under|in|during|amid|despite|through|facing|against|with|when|surviv\w*|test\w*|caus\w*|across",
        text,
    ):
        return key, True, text
    return None


@dataclass(frozen=True)
class Frame:
    strategy: str
    action: str
    phrase: str
    measure: str
    stress: str
    exposed: bool
    direction: int  # +1 favors, -1 counters, 0 unestablished
    hypothesis: bool

    @property
    def scope(self) -> tuple[str, str]:
        return self.measure, self.stress


def disputed_result(text: str, conditions: str = "") -> bool:
    """Invalidation does not establish a result for the other treatment."""
    return has(_DISPUTED, text) or has(_DISPUTED, conditions)


def context_only(text: str) -> bool:
    """A neutral detail can qualify a trial. Competing findings need assessment."""
    cues = (
        _NEGATIVE,
        _SPECULATIVE,
        _HIGH,
        _LOW,
        _BENEFIT,
        r"conflict\w*|inconsisten\w*|incorrect|mislead\w*|wrong|bias\w*|correction|artifact\w*|failed",
    )
    return "?" not in text and not any(has(pattern, text) for pattern in cues)


def unresolved_contrast(text: str, strategy: str, measure: str) -> bool:
    """Counterevidence with unclear context still warrants review."""
    return (
        has(_STRATEGIES[strategy], text)
        and has(_MEASURES[measure], text)
        and has(_NEGATIVE + "|" + _HIGH + "|" + _LOW, text)
    )


def _action(text: str, phrase: str) -> str:
    # Match the operation separately from the cadence. A generic timing
    # expression alone has no power to resolve competing operations.
    if has(
        r"retr(?:y|ies|ying)|re-?attempt\w*|attempts?|back[- ]?off|retransmi\w*|resend\w*|re-?try\w*",
        text,
    ):
        return "retry"
    if has(
        r"schedules?|timers?|cadence|intervals?|policy|strategy|approach|mode|method|pace|delay\w*|spacing|pacing|cycles?|rhythm|rotation|seconds?|minutes?|hours?",
        phrase,
    ):
        return ""
    words = phrase.split()
    return words[-1] if len(words) > 1 else ""


def parse(text: str, conditions: str = "") -> Frame | None:
    """Parse a single proposition with optional separately attributed context."""
    if len(text) + len(conditions) > 4000 or disputed_result(text, conditions):
        return None
    # A further sentence about untested alternatives limits the result. It
    # must never be read as the winning arm of the experiment.
    main = re.split(r"(?<=[.!?])\s+", " ".join(text.lower().split()))
    # A neutral duration or setting after the limitation does not turn an
    # untested comparator into a second result. Keep every disputed clause.
    limitation = (
        r"untested|not tested|not studied|not evaluated|remain\w* (?:open|unknown)"
    )
    main = main[:1] + [
        s
        for s in main[1:]
        if not has(limitation, s) or not context_only(re.sub(limitation, "", s))
    ]
    body = " ".join(main)
    strategies = _matches(_STRATEGIES, body)
    measures = _matches(_MEASURES, body)
    if len(strategies) != 1 or len(measures) != 1:
        return None
    measure = next(iter(measures))
    strategy, match = next(iter(strategies.items()))
    noun = re.match(
        r"[- ](?:rate |interval |paced |time )?(?:\w+(?:ing|ies|tion)|retries|schedules?|timers?|cadence|intervals?|policy|strategy|retry|approach|mode|sampling|control|method|pace|delays?|spacing|pacing|backoff|polls?|cycles?|attempts?|rhythm|rotation|allocation|pricing|supply|replenishment)\b",
        body[match.end() :],
    )
    phrase = match.group() + (noun.group() if noun else "")
    exposure = _exposure(body)
    context = _exposure(conditions.lower())
    if exposure and context and exposure[:2] != context[:2]:
        return None
    if not exposure and not context:
        return None
    if exposure:
        stress, exposed, statement = exposure
    else:
        stress, exposed, _ = context
        statement = body
    hypothetical = has(_SPECULATIVE, statement) or "?" in statement
    up, down = has(_HIGH, statement), has(_LOW, statement)
    contrary = has(_NEGATIVE, statement)
    # A named treatment can be the loser, e.g. "higher X than Y".
    if re.search(
        r"\b(?:than|over|beat|outperform\w*|outpac\w*|surpass\w*|against|instead of|rather than)(?: [\w-]+){0,3} $",
        body[: match.start()],
    ):
        contrary = True
    if has(
        r"beat(?:en)? by|outperformed by|lost to|only for|except for|tied|unchanged|on par|same as|tied with|cancelled",
        body,
    ):
        contrary = True
    direction = 0
    if contrary:
        direction = -1
    elif not hypothetical and not (up and down):
        if up or down:
            direction = 1 if down == (measure in _LOWER_BETTER) else -1
        elif has(_BENEFIT, statement):
            direction = 1
    return Frame(
        strategy,
        _action(body, phrase),
        phrase,
        measure,
        stress,
        exposed,
        direction,
        hypothetical and not contrary,
    )
