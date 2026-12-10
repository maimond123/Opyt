"""excerpt.window — where in a whole body a hit's snippet sits, decided from plain values.

The marked text is what FTS5's `highlight()` returns with `excerpt.OPEN`/`CLOSE` around each
match; here it is built by hand, so no store is needed.
"""
from __future__ import annotations

import pytest

from pipeline.kb import schema
from pipeline.retrieval import engine, excerpt

O, C = chr(excerpt.OPEN), chr(excerpt.CLOSE)


def _mark(text: str, word: str) -> str:
    return text.replace(word, f"{O}{word}{C}")


@pytest.mark.parametrize("case,text,word,width,want_start", [
    # One match deep in a long body: the window opens LEAD characters before it.
    ("one match", "x" * 5000 + "needle" + "y" * 5000, "needle", 1600, 5000 - excerpt.LEAD),
    # A dense cluster late beats a lone match early.
    ("cluster late", "needle" + "x" * 6000 + ("needle " * 5) + "y" * 3000, "needle", 1600,
     6006 - excerpt.LEAD),
    # A match at the very start: the window cannot open before the text.
    ("at the start", "needle" + "x" * 4000, "needle", 1600, 0),
    # A match at the very end: the window still spans `width`, ending at the text's end.
    ("at the end", "x" * 4000 + "needle", "needle", 1600, 4006 - 1600),
    # A text shorter than the window is returned whole.
    ("short text", "a short needle here", "needle", 1600, 0),
    # No marker at all: the body's start.
    ("no match", "x" * 3000, "needle", 1600, 0),
])
def test_the_window_sits_where_the_matches_are(case, text, word, width, want_start):
    snippet, start, end = excerpt.window(_mark(text, word), width)
    assert start == want_start, case
    assert snippet == text[start:end]
    assert end - start == min(width, len(text))
    if word in text:
        assert word in snippet, case


def test_a_hits_snippet_span_slices_the_text_open_returns(kb_home):
    from pipeline.kb.ingest_common import snapshot_hash, store_atom
    from pipeline.retrieval import reads

    conn = schema.connect()
    text = "---\nsource: blog\n---\n\n" + "filler " * 600 + "the zebracorn theorem " + "pad " * 600
    store_atom(conn, dict(
        atom_id="blog:a/p", source_type="blog", what_kind="opinion", who_id="blog:a",
        when_ts="2024-05-01", when_precision="day", about_entities=[], source_url="u",
        raw_hash=snapshot_hash(text), description="d", payload={}, entry_mode="user-saved"),
        text)
    hit = engine.search_atoms(conn, "zebracorn").hits[0]
    conn.close()

    start, end = hit.snippet_span
    assert "zebracorn" in hit.snippet
    assert reads.kb_open("blog:a/p")["raw"][start:end] == hit.snippet


FRONT = ('---\nsource: x-bookmark\nauthor: "@nuxley"\nurl: https://x.com/nuxley/status/1\n'
         'tags:\n  - zebracorn\n---\n\n')


@pytest.mark.parametrize("case,body,want", [
    # A match only in the front matter (a handle, a tag) does not pull the window there: the
    # snippet is the item's opening.
    ("match only in the header", "A post about nothing in particular.", "A post about"),
    # A match near the top would open the window LEAD characters before it, inside the header:
    # it opens at the item's own first character instead.
    ("match near the top", "Short intro, then the zebracorn proof.", "Short intro"),
    # A window LEAD characters before a deep match falls inside a URL: it opens at the URL.
    ("deep match after a URL", "word " * 400 + "see https://x.com/" + "a" * 120 +
     " for the zebracorn" + " pad" * 1000, "https://x.com/"),
    # A URL too long to back out of within LEAD: the window opens after it instead, still before
    # the match.
    ("deep match after a long URL", "word " * 400 + "see https://x.com/" + "a" * 300 +
     " for the zebracorn" + " pad" * 1000, "for the zebracorn"),
], ids=lambda v: v if isinstance(v, str) and len(v) < 30 else "")
def test_the_window_shows_the_items_own_text(case, body, want):
    text = FRONT + body
    snippet, start, end = excerpt.window(_mark(text, "zebracorn"), 1600)
    assert snippet.startswith(want), case
    assert snippet == text[start:end] and start >= excerpt.body_start(text)


def test_the_opening_skips_the_header():
    text = FRONT + "The item's own first line.\n" + "more " * 1000
    snippet, start, end = excerpt.opening(text, 1600)
    assert snippet.startswith("The item's own first line.") and text[start:end] == snippet
    assert excerpt.opening("no header here", 1600) == ("no header here", 0, 14)


def test_a_header_changes_no_ranking_and_the_span_still_slices_open(kb_home):
    """The header stays in the stored body, so `bm25` ranks exactly as before: the item whose
    tag matches still ranks, and both snippets are the items' own text, sliced from `open`."""
    from pipeline.kb.ingest_common import snapshot_hash, store_atom
    from pipeline.retrieval import reads

    conn = schema.connect()
    texts = {"blog:a/tagged": FRONT + "A post whose body never names it. " * 30,
             "blog:a/named": "---\nsource: blog\n---\n\nThe zebracorn, once. " + "pad " * 600}
    for atom_id, text in texts.items():
        store_atom(conn, dict(
            atom_id=atom_id, source_type="blog", what_kind="opinion", who_id="blog:a",
            when_ts="2024-05-01", when_precision="day", about_entities=[], source_url=atom_id,
            raw_hash=snapshot_hash(text), description="d", payload={}, entry_mode="user-saved"),
            text)
    ranked = [r["atom_id"] for r in conn.execute(
        "SELECT b.atom_id FROM bodies_fts JOIN bodies b ON b.body_id = bodies_fts.rowid "
        "WHERE bodies_fts MATCH 'zebracorn' ORDER BY bm25(bodies_fts)")]
    hits = engine.search_atoms(conn, "zebracorn").hits
    recent = engine.search_atoms(conn, None).hits
    conn.close()

    assert [h.atom_id for h in hits] == ranked and len(ranked) == 2
    for h in hits + recent:
        assert not h.snippet.startswith("---")
        start, end = h.snippet_span
        assert reads.kb_open(h.atom_id)["raw"][start:end] == h.snippet
