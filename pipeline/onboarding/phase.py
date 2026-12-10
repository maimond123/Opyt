"""
pipeline/onboarding/phase.py — where setup stands, and the step one `onboard` call may take from
there.

The phases are sources → curation → done, derived from disk on every call and never
stored. The one exception is the `onboard_sources_skipped` marker, which records that the sources
question was put and answered "not yet"; `skip_sources` is its only writer.
"""
from __future__ import annotations

import time
from enum import Enum

from opyt_core.paths import opyt_path
from pipeline.curation import collectors
from pipeline.kb import schema
from pipeline.onboarding import roots
from pipeline.platforms import connections


def decide(*, connected: bool, skipped: bool, pending: list[str]) -> str:
    """The phase, from what the probes found. The first phase still outstanding wins."""
    if not (connected or skipped):
        return "sources"
    if pending:
        return "curation"
    return "done"


class Step(Enum):
    """What one call does when it carries no `start` word."""
    REFUSE_SOURCE = "refuse_source"
    SKIP = "skip"
    CONNECT = "connect"
    NAME_ROOT = "name_root"
    SOURCES_MENU = "sources_menu"
    CURATION = "curation"
    HANDOFF = "handoff"


def next_step(phase: str, source: str | None) -> Step:
    """The step for this call. An explicit `source` is honored at any phase, not only while the
    sources step is outstanding: a connected session still expires, and can belong to the wrong
    account."""
    if source is not None:
        if source not in roots.SOURCE_WORDS:
            return Step.REFUSE_SOURCE
        if source == "skip":
            return Step.SKIP
        return Step.CONNECT if source in roots.LOGIN_URLS else Step.NAME_ROOT
    if phase == "sources":
        return Step.SOURCES_MENU
    if phase == "curation":
        return Step.CURATION
    return Step.HANDOFF


SOURCES_SKIPPED_MARKER = "onboard_sources_skipped"

# How long one `onboard` call waits for a first read under way before it answers. Kept under the
# client's ~60 s call wall, like `progress.PROGRESS_WAIT_SECONDS`, and counted from the start of
# the call, which may already have waited for a sign-in.
WAIT_S = 40.0
_WAIT_POLL_S = 1.0


# What `_store_sources` reports when the store cannot be read. Every value False, so a broken
# read sends the user to the sources phase, which re-checks — never to `done`, which would skip
# a real step.
_NO_STORE_SOURCES = {"oracles": False, "candidates": False}


def derive() -> dict:
    """The whole onboarding picture: what this home can read from, and whether each connected
    platform's collectors have finished their first read."""
    # Scans only profiles OPYT created; see `connections._connected_substack` for why it is not
    # the collector's reader.
    logins = {"x": _safe(connections._connected_x, False),
              "substack": _safe(connections._connected_substack, False)}
    store = _safe(_store_sources, _NO_STORE_SOURCES)
    skipped = _safe(_skipped, False)

    live = roots.connected(logins)
    # Only auto-discovery platforms have collectors, so only they can gate `done` on curation.
    applicable = bool(live)
    connected = applicable or any(store.values())
    # Live platforms still on their first read, and those given up on.
    cur = _safe(lambda: collectors.curation(set(live)), collectors.Curation([], {}))

    out = {
        "sources": {**logins, **store,
                    "skipped": skipped, "ok": connected},
        # Slow: every platform still on its first read has run past `collectors.SLOW_AFTER`.
        "curation": {"applicable": applicable, "pending": cur.pending, "stopped": cur.stopped,
                     "slow": bool(cur.pending) and set(cur.pending) <= set(cur.slow),
                     "unread": cur.unread},
    }
    out["phase"] = decide(connected=connected, skipped=skipped, pending=cur.pending)
    return out


def wait_for_curation(state: dict, deadline: float) -> dict:
    """Re-derive until no connected platform is still on its first read, the read turns slow
    (`curation.slow`: the answer then says to carry on, so waiting holds the user for nothing), or
    `deadline` (a `time.monotonic` reading) passes; the last state. A poll of the store: the
    worker is another process."""
    while (state["phase"] == "curation" and not state["curation"]["slow"]
           and time.monotonic() < deadline):
        time.sleep(_WAIT_POLL_S)
        state = derive()
    return state


def _safe(fn, default):
    """Fail-safe: a broken probe reads as not done, sending the user to a phase that re-checks
    rather than skipping a real step."""
    try:
        return fn()
    except Exception:
        return default


def _store_sources() -> dict:
    """The two roots that leave a row rather than a session: people the user named, and
    candidates a collector already surfaced. Existence, not counts."""
    conn = schema.connect()
    try:
        def any_row(sql: str, *args) -> bool:
            return conn.execute(sql, args).fetchone() is not None
        return {
            "oracles": any_row("SELECT 1 FROM oracles LIMIT 1"),
            "candidates": any_row("SELECT 1 FROM curation_signals LIMIT 1"),
        }
    finally:
        conn.close()


def _skipped() -> bool:
    return opyt_path(SOURCES_SKIPPED_MARKER).exists()


def _put(name: str) -> None:
    """Record that a question was put. Best-effort: a home that cannot be written re-asks, which
    is the harmless direction."""
    try:
        p = opyt_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    except OSError:
        pass


def skip_sources() -> tuple[dict, Step]:
    """Record that the sources question was put and answered "not yet", then re-derive. Returns
    the new state and the step it calls for."""
    _put(SOURCES_SKIPPED_MARKER)
    state = derive()
    return state, next_step(state["phase"], None)
