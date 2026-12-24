"""Find grounded subjects in conversational turns without a model or a side index."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from unicodedata import normalize

from aclarai_contracts import ChatDigest, Evidence, Ref

from .chats import _sentences, _terms
from .frames import Frame, disputed_result, has, parse
from .synthesis import _subject_phrase


def clean(text: str) -> str:
    """Only generated structure may introduce links, headings or line breaks."""
    return " ".join(re.sub(r"[\[\]<>|\x00-\x1f\x7f]", " ", text).split())


def key(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def mentions(name: str, text: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(key(name)) + r"(?!\w)", key(text)))


def label(text: str) -> str:
    return text[:1].upper() + text[1:]


def identity(kind: str, *parts: str) -> str:
    return kind + "-" + sha256("\0".join(map(key, parts)).encode()).hexdigest()[:24]


def joined(items: Iterable[str]) -> str:
    names = list(dict.fromkeys(items))
    if len(names) < 3:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


_DECISION = re.compile(
    r"^(?:(?:in the end|finally|instead|ultimately)[, ]+)?(?:we|i|the team|our team) "
    r"(?:(?:have|had|finally|also) )?(?:chose|selected|decided|settled on|adopted|agreed|approved|picked|switched to|rejected)\b",
    re.IGNORECASE,
)
_CORRECTION = r"correction|corrected|actually|retract\w*|supersed\w*|no longer|instead of|revers\w+|rolled back|mistaken|discarded"
_OBSERVATION = r"measured|observed|found|reported|confirmed|improved|dropped|rose|reduced|increased|fell|failed|tested|tried|took|cut|saved|recorded|weighed|worked|did not|didn.t|no improvement|resolved|completed|reached|passed|unable to|succeeded"
_MISSING = (
    r"(?:never|not|(?:did|has|have|had|was|were|is|are)n['’]t)(?: yet)?(?: been)? "
    r"(?:test(?:ed)?|measured?|check(?:ed)?|verif(?:y|ied)|assess(?:ed)?|evaluated?)"
    r"|untested|unmeasured"
    r"|(?:results?|measurements?) (?:is|are|remain|remains) (?:still )?(?:pending|unavailable|unknown)"
    r"|(?:do not|don['’]t|did not|didn['’]t) (?:yet )?have (?:the |any )?(?:results?|measurements?)"
)
_COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_RATIO = re.compile(rf"\b(?:none|{_COUNT}) (?:out )?of {_COUNT}\b", re.IGNORECASE)
REPORT_KINDS = frozenset({"finding", "decision", "correction", "gap"})
_PROPOSAL = r"propos\w*|suggest\w*|recommend\w*|could|try|might|should|plan to|want to|would|let.s|consider|intend to|will"
_ASSISTANT = {"assistant", "ai", "bot", "chatgpt", "claude", "model"}
_START = re.compile(
    r"^(?:the |a |an )?([\w][\w-]*(?: [\w][\w-]*){0,3}?) "
    r"(?:is (?:defined as |an? |the )|means |refers to |denotes )(.+)",
    re.IGNORECASE,
)
_EXCLUDE = frozenset(
    [
        "am",
        "an",
        "are",
        "but",
        "can",
        "did",
        "do",
        "does",
        "happy",
        "had",
        "has",
        "have",
        "how",
        "i",
        "it",
        "its",
        "could",
        "may",
        "my",
        "our",
        "please",
        "should",
        "that",
        "the",
        "their",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "would",
        "you",
        "your",
    ]
)
_GENERIC = frozenset(
    [
        "actually",
        "again",
        "chose",
        "decided",
        "example",
        "final",
        "first",
        "found",
        "important",
        "instead",
        "know",
        "last",
        "later",
        "measured",
        "more",
        "most",
        "need",
        "next",
        "other",
        "problem",
        "question",
        "results",
        "should",
        "steps",
        "think",
        "today",
        "using",
        "want",
        "great",
        "thanks",
        "very",
        "help",
        "need",
        "sorry",
        "time",
        "today",
        "yesterday",
        "said",
        "says",
        "seems",
        "try",
        "measure",
        "built",
        "make",
        "much",
        "should",
        "find",
        "able",
        "test",
        "every",
        "some",
        "good",
        "different",
        "best",
        "need",
        "thought",
        "welcome",
    ]
)


def classification(
    text: str, role: str, frame: Frame | None, conditions: str = ""
) -> str:
    """Keep attribution separate from what a sentence appears to assert."""
    # A condition can retract the result even when this line only asks a question.
    if not role and disputed_result(text, conditions):
        return "correction"
    if text.endswith(("?", "？")):
        return "question"
    if role.casefold() in _ASSISTANT or re.match(
        r"^(?:gpt|chatgpt|claude|gemini|assistant|bot|ai)\b", role, re.IGNORECASE
    ):
        return (
            "suggestion"
            if has(_PROPOSAL, text)
            or re.match(
                r"^(?:test|start|try|compare|measure|record|use|check|avoid|collect|consider|keep|place|set|add|remove|run|choose|make|look|write|put|take|build)\b",
                text,
                re.IGNORECASE,
            )
            else "reply"
        )
    if (role and disputed_result(text)) or has(_CORRECTION, text):
        return "correction"
    if _DECISION.match(text):
        return "decision"
    if has(_MISSING, text):
        return "gap"
    if has(_PROPOSAL, text) or (frame and frame.hypothesis):
        return "proposal"
    if (
        frame
        or has(_OBSERVATION, text)
        or _RATIO.search(text)
        or re.search(r"\b(?:was|were|is|at|from|to|of) [-+]?\d", text)
    ):
        return "finding"
    return "account"


@dataclass(frozen=True)
class Point:
    evidence: Evidence
    role: str
    kind: str
    frame: Frame | None
    term: str
    definition: str
    contested_omission: bool = False

    @property
    def text(self) -> str:
        return clean(self.evidence.text)

    @property
    def ref(self) -> Ref:
        return self.evidence.ref


def point(record: Evidence, role: str = "") -> Point:
    text = clean(record.text)
    frame = parse(text, record.conditions)
    kind = classification(text, role, frame, record.conditions)
    if kind == "gap":
        # A statement about an unperformed test cannot support either arm.
        frame = None
    definition = ""
    term = ""
    if frame and len(frame.phrase.split()) > 1:
        term = frame.phrase
    elif kind != "question":
        term = _subject_phrase((record,))
        match = _START.match(text)
        if match and key(match[1]) == key(term):
            definition = match[2].strip(". ")
        if not term:
            # A recurring noun phrase before a report verb is a useful local
            # anchor even when the trial has no recognizable treatment frame.
            match = re.match(
                r"^(?:the |a |an )?([\w-]+(?: [\w-]+){0,3}?) "
                r"(?:improved|increased|reduced|lowered|cut|raised|prevented|delayed|produced|replaced|saved|failed|worked|did not)\b",
                text,
                re.IGNORECASE,
            )
            if match:
                term = match[1]
    else:
        match = re.search(
            r"\bwhat (?:is|are) (?:an? |the )?([\w -]{2,52})\?$", text, re.IGNORECASE
        )
        if match:
            term = match[1]
    if len(term) < 2 or not _specific(term):
        term = definition = ""
    return Point(record, role, kind, frame, label(clean(term)), definition)


def _turns(chat: ChatDigest) -> Iterable[Point]:
    doc = chat.document
    for span in _sentences(doc):
        turn = doc.passages[span.turn - 1]
        text = span.resolve(doc)
        if (
            len(text) > 900
            or len(text.split()) < 2
            or not any(c.isalpha() for c in text)
            or re.fullmatch(
                r"(?:thanks(?: a lot| so much)?|thank you(?: very much)?|happy to help|no problem|you.re welcome|of course|sounds good|got it|sure thing|that.s great)[!. ]*",
                text,
                re.IGNORECASE,
            )
        ):
            continue
        if not clean(text):
            continue
        ref = Ref(
            doc.ref.scope,
            doc.ref.source_id,
            f"turn-{span.turn}",
            doc.ref.revision,
            turn.start + span.start,
            turn.start + span.end,
        )
        yield point(Evidence(ref, text, kind="passage"), turn.role)


def _specific(phrase: str) -> bool:
    words = key(phrase).split()
    return (
        bool(words)
        and not set(words) & (_EXCLUDE | _GENERIC)
        and any(c.isalpha() for c in phrase)
    )


def facet(text: str) -> str:
    """Name a concrete choice or the object of a test from its exact wording."""
    match = re.search(
        r"\b(?:chose|selected|picked|adopted|approved|decided on|settled on|switched to|test|assess|compare|measure|evaluate|track|check) "
        r"(?:(?:the|a|an|our) )?([\w-]+(?: [\w-]+){0,2}?)"
        r"(?=[.,;!?]|$| (?:to|for|because|with|in|at|by|as|from|and|or|before|after|on|against|over|during|when|under|rather|every|each|from)\b)",
        text,
        re.IGNORECASE,
    )
    if match and len(match[1]) > 3 and _specific(match[1]):
        return label(match[1])
    return ""


@dataclass(frozen=True)
class Discussion:
    name: str
    points: tuple[Point, ...]
    concepts: tuple[str, ...]
    subject: str


def _topic(chat: ChatDigest, points: tuple[Point, ...]) -> str:
    strong = [p.term for p in points if p.term and (p.definition or p.frame)]
    links = [ex.topic for ex in chat.connections if _specific(ex.topic)]
    terms = [p.term for p in points if p.term]
    # A repeated project name can distinguish conversations that otherwise
    # ask the same question. Ignore auto-generated titles copied from turn 1.
    first = chat.document.passages[0]
    title = clean(first.title)
    anchors = []
    if title != clean(first.text)[:80]:
        candidates = dict.fromkeys(
            phrase
            for phrase in _terms(title[:200])
            if " " in phrase and _specific(phrase)
        )
        for phrase in candidates:
            anchors.extend(phrase for p in points if mentions(phrase, p.text))
    # A named definition or measured intervention beats loose word overlap.
    for names in (strong, terms, anchors, [x for x in links if " " in x], links):
        if names:
            return label(Counter(names).most_common(1)[0][0])
    # Titles can supply a name only if the passages actually use it.
    if (
        2 < len(title) < 54
        and _specific(title)
        and any(mentions(title, p.text) for p in points)
    ):
        return title
    return ""


def _subject(name: str, points: tuple[Point, ...]) -> str:
    actions = {p.frame.action for p in points if p.frame and p.frame.action}
    if len(actions) == 1:
        action = actions.pop()
        if action == "retry":
            return "Retry strategies"
        if len(action) > 2:
            return label(action) + " strategies"
    return name


def discussions(chats: tuple[ChatDigest, ...]) -> Iterable[Discussion]:
    """Group by a named topic, retaining all relevant turns rather than digest clips."""
    groups: defaultdict[str, list[Point]] = defaultdict(list)
    names: dict[str, str] = {}
    named: set[str] = set()
    for chat in sorted(chats, key=lambda c: c.document.ref.source_id):
        points = tuple(_turns(chat))
        if not points:
            continue
        topic = _topic(chat, points)
        fallback = clean(chat.document.passages[0].title)[:85].strip()
        current = topic
        for item in points:
            # Start a new section for an explicit change of subject. Keep
            # references like "it" and follow-ups beside the relevant turn.
            if item.term and (
                item.definition
                or item.frame
                or (not current and item.kind == "finding")
            ):
                current = item.term
            group = key(current) if current else "source/" + chat.document.ref.source_id
            names.setdefault(group, current or fallback or "Discussion")
            if current:
                named.add(group)
            groups[group].append(item)

    for code, items in sorted(groups.items()):
        if not any(p.kind != "question" for p in items):
            continue
        name = names[code]
        if not any(p.kind in REPORT_KINDS or p.definition for p in items) and (
            len(items) < 2
            or (
                code not in named and all(p.kind in {"account", "reply"} for p in items)
            )
        ):
            continue
        # Do not collapse distinct definitions of the same spelling without
        # evidence connecting their meanings. Split conflicting definitions.
        definitions = {key(p.definition) for p in items if p.definition}
        if len(definitions) > 1:
            separated: defaultdict[str, list[Point]] = defaultdict(list)
            sense_by_source: defaultdict[str, set[str]] = defaultdict(set)
            for p in items:
                if p.definition:
                    sense_by_source[p.ref.source_id].add(key(p.definition))
            for p in items:
                senses = sense_by_source.get(p.ref.source_id, set())
                sense = (
                    key(p.definition)
                    if p.definition
                    else next(iter(senses))
                    if len(senses) == 1
                    else ""
                )
                separated[sense].append(p)
            if len(separated) > 1:
                for points in separated.values():
                    details = next((p.definition for p in points if p.definition), "")
                    explicit = f"{name} ({details})" if details else ""
                    if explicit:
                        yield Discussion(explicit, tuple(points), (explicit,), explicit)
                    else:
                        yield Discussion(name, tuple(points), (), name)
                continue
        concepts: dict[str, str] = {code: name} if code in named else {}
        for p in items:
            if p.kind in {"decision", "question", "finding"}:
                detail = facet(p.text)
                if detail and key(detail) not in concepts and len(concepts) < 7:
                    concepts[key(detail)] = detail
        yield Discussion(
            name, tuple(items), tuple(concepts.values()), _subject(name, tuple(items))
        )
