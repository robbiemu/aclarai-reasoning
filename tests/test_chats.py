from dataclasses import replace

import pytest
from aclarai_contracts import Document, Passage, Ref, Scope

from aclarai_reasoning import summarize_chats


def chat(key, *turns):
    passages = []
    offset = 0
    for i, text in enumerate(turns):
        passages.append(
            Passage(
                key,
                "r",
                text,
                offset,
                offset + len(text),
                "Garden",
                "user" if not i % 2 else "assistant",
            )
        )
        offset += len(text) + 1
    return Document(
        Ref(Scope("chats", "local"), key, "doc", "r"), "conversation", tuple(passages)
    )


def test_highlights_keep_exact_attribution_and_cross_source_context():
    a = chat(
        "a",
        "A rain garden?",
        "A rain garden can collect runoff.",
        "We chose an empty lot.",
    )
    b = chat(
        "b", "What should we measure?", "Track water in the rain garden after planting."
    )
    assert summarize_chats((b, a)) == summarize_chats((a, b))
    first, second = summarize_chats((a, b))
    assert [c.turn for c in first.highlights] == [1, 2, 3]
    assert first.highlights[-1].resolve(a) == a.passages[-1].text
    for entry in (first, second):
        assert [c.topic for c in entry.connections] == ["rain garden"]
        assert "rain garden" in entry.connections[0].resolve(entry.document).lower()
    assert not summarize_chats((a,))[0].connections


def test_selections_prioritize_concrete_replies_and_corrections():
    doc = chat(
        "a",
        "How long?",
        "Maybe soon. We measured 12 minutes.",
        "Okay.",
        "Sure.",
        "Correction, the clock stopped.",
    )
    (summary,) = summarize_chats((doc,))
    assert 1 < len(summary.highlights) <= 4
    quotes = [span.resolve(doc) for span in summary.highlights]
    assert "We measured 12 minutes." in quotes
    assert "Correction, the clock stopped." in quotes


def test_no_comparison_between_repeated_or_mixed_sources():
    a = chat("a", "We decided to read.")
    b = chat("b", "We decided to read.")
    assert summarize_chats(()) == ()
    for bad in (
        (a, a),
        (replace(a, kind="paper"),),
        (a, replace(b, ref=replace(b.ref, scope=Scope("hindsight", "local")))),
    ):
        with pytest.raises(ValueError):
            summarize_chats(bad)


def test_clip_long_turn_around_the_actual_connection():
    a = chat("a", "a " * 550 + "a bright comet above the hill " + "a " * 550)
    b = chat("b", "Bright comet!")
    for summary in summarize_chats((a, b)):
        (connection,) = summary.connections
        excerpt = connection.resolve(summary.document)
        assert len(excerpt) <= 360 and "bright comet" in excerpt.casefold()


def test_long_indentation_is_trimmed_before_clipping_without_changing_offsets():
    doc = chat("a", " " * 500 + "Rain garden.   ", "\n" + " " * 500 + "Second turn.")
    (summary,) = summarize_chats((doc,))
    assert [(span.start, span.resolve(doc)) for span in summary.highlights] == [
        (500, "Rain garden."),
        (501, "Second turn."),
    ]


def test_common_phrases_do_not_invent_evidence():
    a, b = chat("a", "Thank you for this."), chat("b", "Thank you for that.")
    assert all(not digest.connections for digest in summarize_chats((a, b)))
    doc = chat("c", "你好！ Café 🌱", "Sí.")
    (summary,) = summarize_chats((doc,))
    assert summary.highlights[0].resolve(doc) == "你好！"
