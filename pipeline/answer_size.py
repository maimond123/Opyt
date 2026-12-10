"""
pipeline/answer_size.py — the size every tool answer fits, measured once, and the two ways an
answer is cut to it: a long text in parts, a long list shortened.

A client takes one tool result up to a limit, and past it does something the model may not
follow: Claude Code saves a text result over 50,000 characters to a file and hands the model a
path, and claude.ai stops near 150,000. So every answer, on this computer and on the web
connector, fits the smallest documented limit, and a cut answer says so before its text, where
the model reads first (docs/plans/2026-12-07-answers-fit-the-client.md).

Plain functions over values: no store, no network.
"""
from __future__ import annotations

import json

# The smallest limit a client documents for one tool result: Claude Code saves a text result
# longer than this to a file, whatever its token count (code.claude.com/docs/en/mcp).
CLIENT_MAX = 50_000
# What a tool's own answer fits. The rest, up to `CLIENT_MAX`, is for what rides on it: the
# riders on this computer, `earlier` on the web connector.
BUDGET = 45_000
# Characters of an item's text one `open` returns. The rest of an `open` answer (its links,
# dates, payload) runs 1,500 to 3,000 characters, measured on a real library.
TEXT_PART = 40_000
# A part ends at a natural break when one falls in its last fifth; else at the hard limit.
_BREAKS = ("\n\n", "\n", ". ")


def size(answer: object) -> int:
    """The answer's length as a client receives it: its JSON as FastMCP writes the text block,
    compact and with non-ASCII kept (pinned in `tests/mcp_session.py`)."""
    return len(json.dumps(answer, separators=(",", ":"), ensure_ascii=False, default=str))


def _end(raw: str, offset: int) -> int:
    """Where the part from `offset` ends: after the last break in the window's last fifth, or at
    `TEXT_PART` when there is none."""
    end = offset + TEXT_PART
    if end >= len(raw):
        return len(raw)
    for brk in _BREAKS:
        at = raw.rfind(brk, offset + TEXT_PART * 4 // 5, end)
        if at != -1:
            return at + len(brk)
    return end


def text_part(raw: str, offset: int) -> dict:
    """What an `open` answer carries for the part of `raw` from `offset`: nothing for a text
    that fits whole, else the part, a `part` sentence saying which part it is and how to get the
    next, where it sits (`raw_offset`, `raw_chars`) and where the next starts (`next_offset`,
    None on the last part). A part is `body_state` "partial", so it is never quoted as the whole
    source. An offset outside the text answers `{"error": ...}`."""
    if not 0 <= offset <= max(len(raw) - 1, 0):
        return {"error": f"offset {offset} is outside this item's text, which has {len(raw)} "
                         f"characters; pass 0, or the `next_offset` an earlier answer gave."}
    end = _end(raw, offset)
    if offset == 0 and end == len(raw):
        return {}
    nxt = end if end < len(raw) else None
    then = (f"open with offset={nxt} returns the next part" if nxt is not None
            else "this is the last part")
    return {"part": f"Characters {offset + 1:,}-{end:,} of {len(raw):,}: only part of this "
                    f"item's text; {then}.",
            "body_state": "partial", "raw": raw[offset:end], "raw_offset": offset,
            "raw_chars": len(raw), "next_offset": nxt}


def shorten(answer: dict, key: str, budget: int | None = None) -> int:
    """Drop items from the end of `answer[key]` until the answer fits `budget` (`BUDGET` when
    None), in place, and return how many items it kept. Ranked lists only: the end is the least
    relevant."""
    items = answer[key]
    over = size(answer) - (BUDGET if budget is None else budget)
    while over > 0 and items:
        # One item and the comma that joined it.
        over -= size(items.pop()) + (1 if items else 0)
    return len(items)
