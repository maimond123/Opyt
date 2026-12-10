"""Curation's work for the background process, and the public reads of its collectors' state.

Curation supplies; the composition entry (`pipeline/background.py`) assembles. Curation's sources
join the process in two ways:
  - Substack's walks and saved content run in the one web pool the process already has, beside
    oracles' web sources and under the same outage state (`web_sources`).
  - Everything else runs on curation's own quotas (`loops`): one loop per X operation (Bookmarks,
    Following, Likes, owned Lists, List members), saved X content, and the local maintenance.

Each collector's success is stamped on its clock (`clock`, `collector_runs`) under the
durable keys below, which `screen`, `onboard` and `oracle` read. A clock is stamped when its walk
completes, never per page, so a success means the whole list was read once.
"""

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from pipeline import refusals
from pipeline.curation import (bookmark_listing, bookmarks, clock, listings, maintenance,
                               saved_items, substack_people, substack_saved,
                               substack_saved_listing, substack_walks, walks, x_collectors, x_walks)
from pipeline.kb import schema
from pipeline.timeparse import parse_ts, utc_now
from pipeline.worker.quota_loop import loop_state
from pipeline.worker.quota_loop.loop import QuotaLoop
from pipeline.worker.quota_loop.retries import OUTAGE_PAUSES_S, PLATFORM_PAUSES_S, Outages
from pipeline.worker.quota_loop.serial import Serial

# Every collector clock key, with the platform whose session it reads and the walk (`listings`)
# whose completion stamps it.
CLOCKS: dict[str, tuple[str, str]] = {
    x_collectors.Lists.collector: (x_walks.PLATFORM, x_collectors.Lists.collector),
    substack_people.Follows.collector: (substack_walks.PLATFORM,
                                        substack_people.Follows.collector),
    substack_people.Subscriptions.collector: (substack_walks.PLATFORM,
                                              substack_people.Subscriptions.collector),
    substack_saved_listing.SIGNAL_COLLECTOR: (substack_walks.PLATFORM,
                                              substack_saved_listing.COLLECTOR),
    x_collectors.Following.collector: (x_walks.PLATFORM, x_collectors.Following.collector),
    x_collectors.Likes.collector: (x_walks.PLATFORM, x_collectors.Likes.collector),
    bookmark_listing.SIGNAL_COLLECTOR: (x_walks.PLATFORM, bookmark_listing.COLLECTOR),
}
COLLECTORS: tuple[str, ...] = tuple(CLOCKS)

# What each collector reads, in the plain words setup's notices use while it is unfinished.
READS: dict[str, str] = {
    x_collectors.Following.collector: "who the user follows on X",
    x_collectors.Likes.collector: "the user's X likes",
    bookmark_listing.SIGNAL_COLLECTOR: "the user's X bookmarks",
    x_collectors.Lists.collector: "the user's X Lists",
    substack_people.Follows.collector: "who the user follows on Substack",
    substack_people.Subscriptions.collector: "the user's Substack subscriptions",
    substack_saved_listing.SIGNAL_COLLECTOR: "the user's saved Substack posts",
}

# The quotas curation's X loops read on (`loops`): where a refusal of the X account shows.
X_QUOTAS: tuple[str, ...] = tuple(x_walks.XAccount().quota(op) for op in (
    bookmark_listing.Bookmarks.operation, x_collectors.Following.operation,
    x_collectors.Likes.operation, x_collectors.Lists.operation, x_collectors.Lists.members))

# How long a platform's first read may run before setup stops waiting for it. Measured
# 2026-12-05 (MCPtrace first-setup sessions dd48c14f, 5fbac9d4, 5b699866, a3038846): a first X
# read of ~800 people finished 50–56 s after the worker started. Ten minutes leaves room for a
# few of a page's one-minute retries.
STALL_LIMIT = timedelta(minutes=10)
STALLED = "stalled"

# How long a first read may run before setup stops asking the host to call again at once and
# tells it to carry on instead. Above the slowest healthy read seen (131 s for 1,190 people,
# MCPsim 2026-12-07), so a healthy read is never told to carry on (David, 2026-12-07).
SLOW_AFTER = timedelta(minutes=3)


def init_schema(conn: sqlite3.Connection) -> None:
    """The tables curation's sources write, on a loop's connection, before any transaction."""
    listings.init_schema(conn)
    saved_items.init_schema(conn)
    maintenance.init_schema(conn)
    clock.init_state_schema(conn)


def web_sources(quota: str, outages: Outages) -> list:
    """Substack's account walks and saved posts, for the web pool spending `quota`; `outages` is
    that pool's, so a Substack pause holds every Substack read at once."""
    via = substack_walks.SubstackAccount(quota, outages)
    return [walks.WalkSource(substack_people.Follows(), via),
            walks.WalkSource(substack_people.Subscriptions(), via),
            walks.WalkSource(substack_saved_listing.SavedPosts(), via),
            substack_saved.SavedSubstackPosts(quota, outages)]


def loops(connect: Callable[[], sqlite3.Connection]) -> list[QuotaLoop]:
    """Curation's own quotas. An X loop is one platform, so an outage stops it whole, as on
    oracles' X loops."""
    def x_loop(source) -> QuotaLoop:
        return QuotaLoop(source.quota, [source], executor=Serial(),
                         outages=Outages(OUTAGE_PAUSES_S, whole_quota=True), connect=connect)

    x, lists = x_walks.XAccount(), x_collectors.Lists()
    return [x_loop(walks.WalkSource(bookmark_listing.Bookmarks(), x)),
            x_loop(walks.WalkSource(x_collectors.Following(), x)),
            x_loop(walks.WalkSource(x_collectors.Likes(), x)),
            # Lists' enumeration starts and finishes the walk; its members read on their own quota.
            x_loop(walks.WalkSource(lists, x)),
            x_loop(walks.WalkSource(lists, x, lists.members, ends=False)),
            QuotaLoop(bookmarks.QUOTA, [bookmarks.SavedXPosts()], executor=Serial(),
                      outages=Outages(PLATFORM_PAUSES_S), connect=connect),
            QuotaLoop(maintenance.QUOTA, [maintenance.Maintenance()], executor=Serial(),
                      outages=Outages(PLATFORM_PAUSES_S), connect=connect)]


@dataclass(frozen=True)
class Curation:
    """Where each connected platform's first read stands. A platform in neither is read."""
    pending: list[str]          # still being read, sorted
    stopped: dict[str, str]     # given up on: platform → `STALLED`, or a refusal's `source:reason`
    slow: list[str] = field(default_factory=list)   # pending past `SLOW_AFTER`, sorted
    unread: list[str] = field(default_factory=list)  # pending platforms' unfinished clocks


@dataclass(frozen=True)
class Reading:
    """One collector clock, as the store has it."""
    platform: str
    finished: bool              # its walk has completed once
    started_at: str | None      # when its open walk began; None when none is open
    collector: str              # its clock key (`CLOCKS`)


def curation(connected: set[str], now: datetime | None = None) -> Curation:
    """Where each connected platform's first read stands (gather, then `decide`)."""
    if not connected:
        return Curation([], {})
    conn = schema.connect()
    try:
        ok = {r.collector for r in clock.list_runs(conn) if r.ok}
        readings = [Reading(platform, key in ok, _open_walk_start(conn, walk), key)
                    for key, (platform, walk) in CLOCKS.items()]
    finally:
        conn.close()
    held = {x_walks.PLATFORM: _x_refused()}
    return decide(connected, readings, held, now or utc_now())


def decide(connected: set[str], readings: list[Reading], held: dict[str, str | None],
           now: datetime) -> Curation:
    """Per connected platform, judged alone because platforms are connected one at a time:

    | the platform's collectors                              | it is                 |
    |--------------------------------------------------------|-----------------------|
    | every one has finished a walk                          | read                  |
    | some have not, and the platform is refused (`held`)    | stopped: the refusal  |
    | some have not, and one's walk began over `STALL_LIMIT` ago | stopped: `STALLED` |
    | some have not, and one's walk began over `SLOW_AFTER` ago  | pending, and slow  |
    | some have not                                          | pending               |
    """
    pending, stopped, slow, unread_keys = [], {}, [], []
    for platform in sorted(connected):
        unread = [r for r in readings if r.platform == platform and not r.finished]
        if not unread:
            continue
        if held.get(platform):
            stopped[platform] = held[platform]
        elif any(_older(r.started_at, now, STALL_LIMIT) for r in unread):
            stopped[platform] = STALLED
        else:
            pending.append(platform)
            unread_keys += [r.collector for r in unread]
            if any(_older(r.started_at, now, SLOW_AFTER) for r in unread):
                slow.append(platform)
    return Curation(pending, stopped, slow, unread_keys)


def reading(unread: list[str]) -> str:
    """The unfinished collectors in plain words, in `READS` order: "A", "A and B", "A, B and C"."""
    words = [phrase for key, phrase in READS.items() if key in unread]
    return words[-1] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _older(started_at: str | None, now: datetime, than: timedelta) -> bool:
    started = parse_ts(started_at)
    return started is not None and now - started > than


def _open_walk_start(conn: sqlite3.Connection, walk: str) -> str | None:
    current = listings.current(conn, walk)
    return current.started_at if current is not None and current.state in listings.OPEN else None


def _x_refused() -> str | None:
    """The refusal holding curation's X loops (`refusals.WORDS`' key), or None. A refusal
    refuses every request to X alike, so one paused loop speaks for all of them."""
    for quota in X_QUOTAS:
        s = loop_state.read_state(quota)
        if s is None or s["state"] != "paused":
            continue
        key = s["cause"] if s["cause"] == refusals.SESSION else refusals.from_cause(s["cause"])
        if key in refusals.WORDS:
            return key
    return None
