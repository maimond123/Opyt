"""
pipeline/look/look.py — flow: search outside the library now, on the sources the user names
(X when none is named), and hand back what each found, with links and the `hopper` arguments that
would save it. Reads nothing of the store and writes nothing.

Two ways to ask. `names`, a few named things, are searched side by side on each source (`lanes`),
and a find is kept only if it names one (`intake`). `x_search` is a line in X's own search syntax, sent to X as written with only the
window's first day added; with no name in it there is nothing to check. Either way the answer
carries `searched`, the exact lines X was sent, because X answers a mistyped handle or filter with
nothing rather than an error.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from pipeline.look import adapters, lanes, x_candidates

MAX_NAMES = 3
# No ceiling on how far back to ask: a researcher's back catalogue is a real
# window, each source narrows the ask to what it can serve (`lanes.window_days`), and `limit`
# bounds what any window can return.
DAYS = 7
BUDGET_S = 40.0
ASKED = 20          # results asked of each source per spelling; every find is shown
DEFAULT_SOURCES = ["x"]

_SUBSTACK_HOST = re.compile(r"^https?://([^/]+\.)?substack\.com/", re.I)
_WS = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z0-9]+")
# The window is `days`; a date filter of the caller's own would fight it.
_DATE_FILTER = re.compile(r"(?<!\S)-?(since|until|since_time|until_time):", re.I)

# The tool's description, on this computer (`mcp_server/look_tools.py`) and on the web
# (`service/connector.py`), which relays the call to this computer.
DESCRIPTION = """\
Search OUTSIDE the user's library, right now: X, unless `sources` names Substack, arXiv, OpenAlex \
or GitHub. Use it for what people are saying about a named thing, or to answer a precise question \
from what people posted ("what did Anthropic and OpenAI actually find?"). It writes nothing, and \
takes up to a minute.

`names` are searched as phrases, and a result is kept only if it names one: give the thing's name \
(a model, paper, benchmark, a lab's program), never a subject. `x_search` is instead a line in X's \
own search syntax, sent as written: `from:handle`, `-word`, `min_faves:100`, `url:`, \
`quoted_tweet_id:`, `conversation_id:`, OR and quoted phrases. `searched` in the answer holds \
the exact lines X was sent: a mistyped handle or filter finds nothing rather than an error. When \
the results miss, search again with other words.

What comes back is not the user's own: never present it as theirs or their people's. Cite each \
result with its `cite` link. To read a post's whole thread, `open` its link. When the user asks \
for a reader view of results, save each one with `hopper` and its `save` arguments, then call \
`reader_view` with the `atom_id`s that returns. Do not ask first.

Args:
    names: 1 to 3 things, each a name or {"name": "Chai-2", "spellings": ["Chai 2"], \
"context": ["antibody"]}. `context` is for X only: a word any on-topic post would carry, for a \
name that is also a common word or another thing ("Chai-2" without "antibody" finds football).
    x_search: a line in X's search syntax, instead of `names`. X only. No `since:` or `until:`: \
`days` sets the window.
    sources: any of "x", "substack", "arxiv", "openalex", "github"; "x" when left out.
    days: how far back, a whole number of days (default 7). X and Substack reach back a month at \
most; past 90 days OpenAlex answers with the most-cited work first.
"""

# What the host does with the answer.
PRESENT = (
    "These were found just now, outside the user's library, over the last {days} days. None of "
    "it comes from the user's own people: never present a result as theirs. Cite each result you "
    "show with its `cite` link. To read a post's whole thread, `open` its link. For a reader view "
    "of results, save each with hopper and its `save` arguments, then call reader_view with the "
    "`atom_id`s it returns, without asking. A source given as a `status` instead of a count was "
    "not searched this time, and `not_searched` lists the spellings a count leaves out: tell the "
    "user so in your own words, with its `say` and `step` when it carries them, and never give "
    "a cause it does not give.")

# Appended when a source could not be asked as far back as the user wanted.
SHORTER = (
    "\n\nThese sources cannot be searched that far back and were searched over less: {sources}. "
    "So do not tell the user there is nothing on one of them over the whole window — you did not "
    "look. Say what you searched where, in your own plain words, only if it changes what they "
    "should make of the answer.")


def run(*, names=None, sources=None, days=None, x_search=None, now: datetime,
        registry: dict | None = None) -> dict:
    registry = adapters.adapters() if registry is None else registry
    if x_search is None:
        rows, problems = asks(names, sources, list(registry))
    else:
        rows, problems = filtered(x_search, names, sources, list(registry))
    days, more = window(days)
    if problems := problems + more:
        return {"status": "refused", "reason": " ".join(problems)}
    found = lanes.search(rows, registry, since=now - timedelta(days=days), now=now, limit=ASKED,
                         budget_s=BUDGET_S)
    short = narrowed(rows, registry, days)
    answer = {"status": "ok", "days": days,
              "names": by_name(rows, found, newest_first=not lanes.landscape(days)),
              "next": PRESENT.format(days=days)}
    if lines := sent(rows, found, registry, days, now):
        answer["searched"] = lines
    if short:
        answer["searched_less"] = short
        answer["next"] += SHORTER.format(
            sources=", ".join(f"{s} over {d} days" for s, d in sorted(short.items())))
    return answer


def asks(raw, sources, every_source) -> tuple[list[dict], list[str]]:
    """`([{name, text, sources, context}], problems)`: one row per spelling of each named thing,
    its name first, searched on `sources` (X when none is given)."""
    items = _list(raw)
    chosen = _strings(sources) or DEFAULT_SOURCES
    problems = []
    if not 1 <= len(items) <= MAX_NAMES:
        problems.append(f"Name 1 to {MAX_NAMES} things to look for, or give `x_search` "
                        f"(got {len(items)}).")
    if bad := [s for s in chosen if s not in every_source]:
        problems.append(f"Unknown sources {', '.join(bad)}; look searches "
                        f"{', '.join(every_source)}.")
    rows = []
    for i, item in enumerate(items[:MAX_NAMES]):
        item = {"name": item} if isinstance(item, str) else item if isinstance(item, dict) else {}
        name = item.get("name").strip() if isinstance(item.get("name"), str) else ""
        texts = spellings(name, _strings(item.get("spellings")))
        if not texts or texts[0] != name:
            problems.append(f"names[{i}] needs a name.")
            continue
        rows += [{"name": name, "text": text, "sources": chosen,
                  "context": _strings(item.get("context"))} for text in texts]
    return rows, problems


def spellings(name: str, others: list[str]) -> list[str]:
    """`name` and its other spellings, each searched on its own: once each, case and spacing
    aside, and only those holding a word to search."""
    out, seen = [], set()
    for text in [name, *others]:
        norm = _WS.sub(" ", text.strip().lower())
        if _WORD.search(text) and norm not in seen:
            seen.add(norm)
            out.append(text)
    return out


def filtered(x_search, names, sources, every_source) -> tuple[list[dict], list[str]]:
    """`([row], problems)`: the one row of a search in X's own syntax, marked `line` so it is sent
    as written. It runs on X alone, since no other source reads that syntax."""
    line = x_search.strip() if isinstance(x_search, str) else ""
    problems = []
    if not line:
        problems.append("`x_search` needs a line to search.")
    if _list(names):
        problems.append("Give `names` or `x_search`, not both.")
    if any(s != "x" for s in _strings(sources)):
        problems.append("`x_search` runs on X alone: no other source reads its filters.")
    if _DATE_FILTER.search(line):
        problems.append("Leave `since:` and `until:` out of `x_search`: `days` sets the window.")
    if "x" not in every_source:
        problems.append("X cannot be searched on this install.")
    return [{"name": line, "text": line, "sources": ["x"], "context": [], "line": True}], problems


def sent(rows: list[dict], found: dict, registry: dict, days: int, now: datetime) -> list[str]:
    """The exact lines X was sent, in the order asked: each row X searched or failed on, built as
    the X adapter builds it over the window X was searched (`lanes.window_days`)."""
    if "x" not in registry:
        return []
    since = now - timedelta(days=lanes.window_days(registry["x"], days))
    return [x_candidates.dated(row["text"], since) if row.get("line")
            else x_candidates.raw_query(row["text"], row["context"], since)
            for row in rows if "x" in row["sources"] and _sent_to_x(found.get((row["text"], "x")))]


def _sent_to_x(got) -> bool:
    """Whether X was sent this row: it answered, refused or failed, rather than being left
    unasked or out of time."""
    return isinstance(got, list) or (isinstance(got, dict) and got.get("status") not in (
        None, lanes.UNAVAILABLE, lanes.UNCHECKED))


def window(days) -> tuple[int, list[str]]:
    """`(days, problems)`: how far back to look, `DAYS` unless given."""
    if days is None:
        return DAYS, []
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        return DAYS, [f"`days` is a whole number of 1 or more (got {days!r})."]
    return days, []


def narrowed(rows: list[dict], registry: dict, days: int) -> dict[str, int]:
    """The searched sources that cannot be asked as far back as `days`, each with the window it
    was searched over instead. Empty when every source served the whole ask."""
    asked = {s for row in rows for s in row["sources"]}
    got = {s: int(lanes.window_days(registry[s], days)) for s in asked}
    return {s: d for s, d in got.items() if d < days}


def by_name(rows: list[dict], found: dict, *, newest_first: bool = True) -> list[dict]:
    """Per name: what each source came to (how many distinct finds, or the status of why it has
    none), every find, and `not_searched`: the spellings a count leaves out because that source
    did not answer them, each with its status, so a partly failed name keeps its failures.

    Newest first for a window short enough that every find is news. Over a long window the
    sources' own order is kept instead: asked for a landscape, OpenAlex answers most-cited first
    (`openalex_candidates.sort_for`) and GitHub by stars, and that order is the point of asking.
    """
    out: dict[str, dict] = {}
    for row in rows:
        entry = out.setdefault(row["name"], {"name": row["name"], "by_source": {}, "_finds": {},
                                             "_missed": []})
        for source in row["sources"]:
            got = found.get((row["text"], source), {"status": lanes.UNCHECKED})
            if isinstance(got, dict):
                entry["by_source"].setdefault(source, got)
                entry["_missed"].append({"spelling": row["text"], "source": source, **got})
            else:
                entry["_finds"].setdefault(source, {}).update({c.candidate_id: c for c in got})
    for entry in out.values():
        entry["results"] = {}
        finds = entry.pop("_finds")
        for source, held in finds.items():
            shown = list(held.values())
            if newest_first:
                shown.sort(key=lambda c: c.published or "", reverse=True)
            entry["by_source"][source] = len(shown)
            if shown:
                entry["results"][source] = [_result(c) for c in shown]
        if missed := [m for m in entry.pop("_missed") if m["source"] in finds]:
            entry["not_searched"] = missed
    return list(out.values())


def _result(c) -> dict:
    """A find with what saving it takes. A post on X is shown whole (its summary holds the whole
    post up to `MAX_SUMMARY_CHARS`); every other source keeps the card's opening. A custom-domain
    Substack post needs `kind_hint`: its address says nothing about Substack."""
    card = lanes.card(c)
    if c.source == "x":
        card["snippet"] = c.summary or ""
    if (c.payload or {}).get("paid"):
        return {**card, "paid": True}
    save = {"reference": c.url, "confirm": True}
    if c.source == "substack" and not _SUBSTACK_HOST.match(c.url or ""):
        save["kind_hint"] = "substack"
    return {**card, "save": save}


def _list(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def _strings(value) -> list[str]:
    return [v.strip() for v in _list(value) if isinstance(v, str) and v.strip()]
