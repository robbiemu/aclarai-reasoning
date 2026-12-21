"""Local, extractive chat digests. A shared phrase is a navigation aid only."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace

from aclarai_contracts import ChatDigest, ChatExcerpt, Document

# Ignore conversational scaffolding when looking for connections. Keep the
# source text, language and punctuation exactly as supplied in the transcript.
_STOP = frozenset(
    """about after again also and answer another any are assistant back because
    before being been both but can chat could did does each first for from get
    give going good had has have help here how into its just know like make more
    most much need now one only other our over please question same should some
    tell than thank thanks that the their them then there these they this those
    through use used using user want was way were what when where which while
    who why will with without would you your""".split()
)
_WORD = re.compile(r"[^\W\d_][\w-]{2,47}\b")
_BREAK = re.compile(r"(?<=[.!?。？！])\s+|[\r\n]+")
_PRIORITY = re.compile(
    r"\b(?:actually|correction|instead|decided|agreed|chose|prefer|measured|"
    r"found|result|next step|follow[- ]up|because|however|but|avoid|remember)\b",
    re.I,
)


def _terms(text: str):
    previous = None
    for match in _WORD.finditer(text):
        term = match[0].casefold()
        if term in _STOP:
            previous = None
            continue
        if previous and text[previous.end() : match.start()].isspace():
            yield previous[0].casefold() + " " + term
        if len(term) >= 5:
            yield term
        previous = match


def _sentences(doc: Document):
    for turn, passage in enumerate(doc.passages, 1):
        text = passage.text
        start = 0
        for boundary in _BREAK.finditer(text):
            part = text[start : boundary.start()]
            if part.strip():
                yield ChatExcerpt(
                    turn,
                    start + len(part) - len(part.lstrip()),
                    start + len(part.rstrip()),
                )
            start = boundary.end()
        part = text[start:]
        if part.strip():
            yield ChatExcerpt(
                turn, len(text) - len(part.lstrip()), start + len(part.rstrip())
            )


def _clip(doc, sentence, focus=""):
    """Keep long turns bounded and a shared phrase inside its quoted context."""
    text = sentence.resolve(doc)
    if len(text) <= 360:
        return sentence
    offset = 0
    if focus:
        match = re.search(r"\s+".join(map(re.escape, focus.split())), text, re.I)
        if match:
            offset = max(0, match.start() - 100)
    end = min(len(text), offset + 360)
    if end < len(text):
        end = max(text.rfind(" ", offset + 240, end), 0) or end
    return replace(sentence, start=sentence.start + offset, end=sentence.start + end)


def _select(doc: Document):
    """Include the opening request, then prefer distinct, specific follow-ups."""
    title = set(_terms(doc.passages[0].title))
    matches = {}
    ranked = []
    for span in _sentences(doc):
        text = span.resolve(doc)
        terms = set(_terms(text))
        score = (
            3 * bool(_PRIORITY.search(text))
            + 2 * bool(re.search(r"\d", text))
            + min(3, len(terms & title))
            + min(2, len(terms) / 4)
        )
        ranked.append((score, span))
        for term in terms:
            if term not in matches or score > matches[term][0]:
                matches[term] = score, span
    if not ranked:
        raise ValueError("empty conversation")
    chosen = [ranked[0][1]]
    roles = {doc.passages[chosen[0].turn - 1].role}
    ordered = sorted(ranked[1:], key=lambda pair: -pair[0])
    # Give another speaker priority over repeated passages by the same person.
    for _, span in ordered:
        if doc.passages[span.turn - 1].role not in roles:
            chosen.append(span)
            break
    for _, span in ordered:
        if len(chosen) >= 4:
            break
        if all(s.turn != span.turn for s in chosen):
            chosen.append(span)
    highlights = tuple(_clip(doc, s) for s in sorted(chosen, key=lambda s: s.turn))
    return highlights, matches


def summarize_chats(documents: tuple[Document, ...]) -> tuple[ChatDigest, ...]:
    """Group recurring terms across distinct sources without an all-pairs search."""
    if not documents:
        return ()
    scope = documents[0].ref.scope
    if (
        scope.provider != "chats"
        or scope.tags
        or len({d.ref.source_id for d in documents}) != len(documents)
        or any(
            d.ref.scope != scope or d.kind != "conversation" or not d.passages
            for d in documents
        )
    ):
        raise ValueError("expected distinct local conversations in one scope")
    selected = {}
    counts = Counter()
    for doc in documents:
        highlights, matches = _select(doc)
        selected[doc.ref.source_id] = highlights, matches
        counts.update(matches.keys())

    # Prefer shared phrases to isolated words. Each chat contributes to at
    # most three topics. Drop any topic left with only one participant.
    groups = defaultdict(list)
    for doc in documents:
        key = doc.ref.source_id
        matches = selected[key][1]
        terms = (term for term in matches if counts[term] >= 2)
        candidates = sorted(
            terms, key=lambda t: (" " not in t, -counts[t], -matches[t][0], t)
        )
        used = set()
        for term in candidates:
            if used.intersection(term.split()):
                continue
            span = _clip(doc, matches[term][1], term)
            if term not in " ".join(span.resolve(doc).casefold().split()):
                continue
            groups[term].append((key, replace(span, topic=term)))
            used.update(term.split())
            if len(used) >= 3:
                break
    links = defaultdict(list)
    for term, group in sorted(groups.items()):
        if len(group) >= 2:
            for key, span in group:
                links[key].append(span)
    return tuple(
        ChatDigest(doc, selected[doc.ref.source_id][0], tuple(links[doc.ref.source_id]))
        for doc in sorted(documents, key=lambda d: d.ref.source_id)
    )
