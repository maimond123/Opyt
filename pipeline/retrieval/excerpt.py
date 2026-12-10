"""
pipeline/retrieval/excerpt.py — which part of a whole body a search hit shows.

A hit's `snippet` is a window of its body, placed where the query's matches are densest. The
engine gathers the match positions from FTS5's `highlight()`, which wraps each match in the two
marker characters below; this module only decides, from that marked text, where the window goes.
FTS5's own `snippet()` stops at 64 tokens, too short to judge a hit by.

A stored body opens with the YAML front matter every ingest writes (source, author, url, tags).
The window never shows it, and a match in it (an author's handle, a tag) does not place the
window: the snippet is the item's own text. The front matter stays in the stored body, which is
what `open` returns and what the index ranks, so offsets still slice `open`'s text and ranking is
unchanged.
"""
from __future__ import annotations

from bisect import bisect_left

WIDTH = 1600          # characters in a search hit's window
LEAD = 100            # characters of context kept before the window's first match

# The markers `highlight()` is asked to wrap each match in, as code points: control characters,
# so they never collide with a body's own text.
OPEN, CLOSE = 1, 2


def _unmark(marked: str) -> tuple[str, list[int]]:
    """The body without markers, and where each match starts in it."""
    out: list[str] = []
    starts: list[int] = []
    at = 0
    for ch in marked:
        if ch == chr(OPEN):
            starts.append(at)
        elif ch != chr(CLOSE):
            out.append(ch)
            at += 1
    return "".join(out), starts


def body_start(text: str) -> int:
    """Where the item's own text starts: past the front matter (`---` lines and the blank lines
    after them), or 0 when the text has none."""
    if not text.startswith("---\n"):
        return 0
    close = text.find("\n---\n", 3)
    if close < 0:
        return 0
    at = close + len("\n---\n")
    while at < len(text) and text[at].isspace():
        at += 1
    return at


def _word_start(text: str, lo: int, floor: int, first: int) -> int:
    """`lo` moved to the start of a word, so the window never opens mid-word or mid-URL: back to
    the space before it within `LEAD` characters (or to `floor`), else forward past the next
    spaces when that stays at or before `first`, the window's first match. `lo` itself when
    neither is possible (one unbroken run of text holds both)."""
    for at in range(lo, max(floor, lo - LEAD) - 1, -1):
        if at == floor or text[at - 1].isspace():
            return at
    at = lo
    while at < first and not text[at].isspace():
        at += 1
    while at < first and text[at].isspace():
        at += 1
    return at if at < first or text[at - 1].isspace() else lo


def opening(text: str, width: int = WIDTH) -> tuple[str, int, int]:
    """`(snippet, start, end)`: the first `width` characters of the item's own text."""
    lo = body_start(text)
    hi = min(len(text), lo + width)
    return text[lo:hi], lo, hi


def window(marked: str, width: int = WIDTH) -> tuple[str, int, int]:
    """`(snippet, start, end)`: the `width`-character window of the item's own text that holds
    the most match starts, opened `LEAD` characters before its first match at the start of a
    word, and clamped to the text past its front matter. `start`/`end` are offsets into the
    unmarked body, the text `open` returns. With no match past the front matter, the window is
    the item's opening."""
    text, starts = _unmark(marked)
    floor = body_start(text)
    starts = starts[bisect_left(starts, floor):]
    best_lo, best_count = floor, 0
    for s in starts:
        lo = max(floor, s - LEAD)
        hi = min(len(text), lo + width)
        lo = max(floor, hi - width)      # a window near the end still spans `width`
        count = bisect_left(starts, hi) - bisect_left(starts, lo)
        if count > best_count:
            best_lo, best_count = lo, count
    first = starts[bisect_left(starts, best_lo)] if best_count else best_lo
    best_lo = _word_start(text, best_lo, floor, first)
    hi = min(len(text), best_lo + width)
    return text[best_lo:hi], best_lo, hi
