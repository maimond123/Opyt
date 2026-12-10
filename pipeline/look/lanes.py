"""
pipeline/look/lanes.py — search a few names on `look`'s sources now, side by side, under a
time budget, and show what each found. Writes nothing.

Each source answers one lane: its spellings in turn, paced by its courtesy gap, through its
adapter and the name check (`intake`). A source that cannot usefully be asked as far
back as the caller wants is searched over its own `max_window_days` instead (`window_days`), so a
long ask does not come back empty from the sources that cannot serve it. What a lane could not do
says so, as `{status, ...}`:

  | status        | means                                               | carries               |
  |---------------|-----------------------------------------------------|-----------------------|
  | `refused`     | the source refused, for a reason `refusals` names   | reason, say, step,    |
  |               | (now, or when its breaker opened)                   | until                 |
  | `unavailable` | the source cannot be asked now (X: not connected)   | say, step             |
  | `unchecked`   | the lane ran out of time before this spelling       |                       |
  | `failed`      | the request failed for any other reason             | detail                |
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from pipeline import refusals
from pipeline.look import intake
from pipeline.look.candidates import Candidate
from pipeline.look.source_search import available, standing_refusal
from pipeline.ingestion.utils import log
from pipeline.retrieval.cards import cite

UNAVAILABLE, UNCHECKED, FAILED, REFUSED = "unavailable", "unchecked", "failed", "refused"
# Not asked because the source keeps failing (its breaker is open), when it declares no words.
_RESTING = "it failed several times in a row, so it is not being asked for a few minutes"
LANDSCAPE_OVER_DAYS = 90    # past this a window is read as a landscape, not as news
# As much of a find's text as `look` shows: enough to judge it by.
SNIPPET_CHARS = 400


def search(rows: list[dict], registry: dict, *, since: datetime, now: datetime, limit: int,
           budget_s: float) -> dict:
    """`{(text, source): [candidates] | {status, ...}}`: every row's `text` on each of its
    `sources`, narrowed by its `context`, the finds kept by the name check. A row marked `line` is
    a line in X's own search syntax (`look`'s `x_search`): it is sent as written, and with no name
    in it there is nothing to check. Never raises: a source's failure is its own status."""
    lanes: dict[str, list[dict]] = {}
    for row in rows:
        for source in row["sources"]:
            lanes.setdefault(source, []).append(row)
    deadline = time.monotonic() + budget_s
    asked_days = (now - since).total_seconds() / 86400.0

    def lane(source: str) -> dict:
        adapter, out = registry[source], {}
        if not available(adapter):
            why = not_asked(adapter)
            return {(row["text"], source): why for row in lanes[source]}
        gap = float(getattr(adapter, "min_interval_s", 0.0) or 0.0)
        since_here = now - timedelta(days=window_days(adapter, asked_days))
        for i, row in enumerate(lanes[source]):
            text = row["text"]
            if i and gap:
                time.sleep(gap)
            if time.monotonic() > deadline:
                out[(text, source)] = {"status": UNCHECKED}
                continue
            try:
                if row.get("line"):
                    out[(text, source)] = adapter.search_line(text, since=since_here, limit=limit)
                else:
                    page = adapter.search(text, since=since_here, limit=limit, now=now,
                                          context=row["context"])
                    out[(text, source)] = intake.named(page, text)[0]
            except Exception as e:
                log(f"[lanes] {source} failed for {text!r}: {type(e).__name__}: {e}")
                out[(text, source)] = failure(e)
        return out

    if not lanes:
        return {}
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        return {k: v for part in pool.map(lane, lanes) for k, v in part.items()}


def failure(exc: BaseException) -> dict:
    """A raise as a lane's status: `refused` with what it means when `refusals` names it, else
    `failed` with the source's own words."""
    if m := refusals.meaning(exc):
        return refused(m)
    return {"status": FAILED, "detail": f"{type(exc).__name__}: {exc}"[:200]}


def refused(m: refusals.Meaning) -> dict:
    out = {"status": REFUSED, "reason": f"{m.source}:{m.reason}", "say": m.says}
    if m.step:
        out["step"] = m.step
    if m.until is not None:
        out["until"] = datetime.fromtimestamp(m.until, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    return out


def not_asked(adapter) -> dict:
    """Why a source that is not `available` was not asked: the refusal its breaker opened on
    when it keeps one, else the adapter's own words for being unavailable."""
    if (refusal := standing_refusal(adapter)) and (m := refusals.meaning(refusal)):
        return refused(m)
    out = {"status": UNAVAILABLE,
           "say": getattr(adapter, "unavailable_says", None) or _RESTING}
    if step := getattr(adapter, "unavailable_step", None):
        out["step"] = step
    return out


def window_days(adapter, days: float) -> float:
    """How far back a source is actually searched: `days`, narrowed to the source's own
    `max_window_days` when it declares one.

    Declared on the adapter and applied here rather than in the adapter, so one decision serves
    both the search and the answer that reports the window it used.
    """
    cap = float(getattr(adapter, "max_window_days", 0.0) or 0.0)
    return days if cap <= 0 else min(days, cap)


def landscape(days: float | None) -> bool:
    """Whether a window that long is a landscape rather than news.

    One line, read in two places that must not disagree: which order OpenAlex is asked in
    (`openalex_candidates.sort_for`) and which order the answer shows (`look.by_name`). Inside it
    every find is recent, so date order is the useful one and citation counts are all about zero —
    sorted by them, a page comes back tied in an order OpenAlex does not define. Beyond it the
    newest page of a five-year window is a recency slice of minor work, not the field, and
    re-sorting a ranked page by date would cut the most-cited work out of what the host sees.
    """
    return days is not None and days > LANDSCAPE_OVER_DAYS


def card(c: Candidate) -> dict:
    """A find as the host shows it: who or what, when, its link, and the opening of its text."""
    return {"title": c.title, "when": (c.published or "")[:10] or None,
            "cite": cite(c.url, c.title, c.kind, c.published),
            "snippet": (c.summary or "")[:SNIPPET_CHARS]}
