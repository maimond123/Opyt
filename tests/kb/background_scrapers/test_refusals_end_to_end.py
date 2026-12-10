"""Each refusal followed through the real worker loop, from the first refused request to recovery:
what pauses, what the refusing source is asked meanwhile, that no item is charged or given up, and
what `progress` and the rider say at each stage.

The loops are the ones the `scrapers` job runs (`oracles/sources/loops.py`), with their real
sources, executors and retry rules. Only the transports are faked, at their edge: x.com answers
through `XClient` over a fake `XTransport` (the real one's wording of a refusal kept), OpenAlex
through `registry.host_request`. The clock is injected, and the executor's sleep is simulated: it
moves the clock to the instant the loop chose to sleep until, so a three-day lock runs in a moment.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import pipeline.platforms.x.query_ids as query_ids
import pipeline.platforms.x.rate as x_rate
from pipeline.oracles import asks, milestones, registry, roster, told, windows
from pipeline.oracles.sources import loops
from pipeline.oracles.sources import scraper_tables
from pipeline.oracles.sources.timeline import pages, walks
from pipeline.oracles.sources.timeline.walks import QUOTA as X
from pipeline.oracles.sources.web.platform import QUOTA as WEB
from pipeline.kb import schema
from pipeline.platforms import sessions
from pipeline.platforms.papers import registry as paper_registry
from pipeline.platforms.x import local as x_local
from pipeline.platforms.x.contracts import XResponse
from pipeline.platforms.x.request import XClient
from pipeline.worker import liveness
from pipeline.worker.quota_loop import loop_state, retries
from pipeline.worker.quota_loop.retries import Outages, PLATFORM_PAUSES_S
from pipeline.worker.quota_loop.source import NEW_POSTS, Outcome, Unit, Item, Retry

from tests.platforms.test_x_account_refusal import LOCKED

HOUR = 3600.0
T0 = datetime(2026, 12, 7, 12, tzinfo=timezone.utc).timestamp()


class Clock:
    def __init__(self, t: float = T0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def dt(self) -> datetime:
        return datetime.fromtimestamp(self.t, timezone.utc)


@pytest.fixture()
def clock(monkeypatch):
    """One clock for the loop, the page's read stamp, X's rate meter and the milestones the rider
    reads, so a simulated day is a day to all of them."""
    c = Clock()
    monkeypatch.setattr(milestones, "utc_now", c.dt)
    monkeypatch.setattr(pages, "utc_now", c.dt)
    monkeypatch.setattr(walks, "utc_now", c.dt)
    monkeypatch.setattr(x_rate, "time", SimpleNamespace(time=c))
    monkeypatch.setattr(x_rate, "_RATE_STATE", {})
    return c


@pytest.fixture(autouse=True)
def worker_beating(monkeypatch):
    monkeypatch.setattr(liveness, "repair_or_report_cached",
                        lambda **kw: {"ok": None, "status": "unknown"})


@pytest.fixture()
def conn(kb_home):
    c = schema.connect()
    registry.init_state_schema(c)
    scraper_tables.init_schema(c)
    told.init_schema(c)
    yield c
    c.close()


def _drive(loop, conn, clock, *, look, limit=400):
    """Run the loop's real executor until it goes idle with nothing it means to retry, sleeping
    by moving the clock. `look(clock)` is called at every sleep: what the user would see then."""
    seen = []

    def sleep_until(until):
        seen.append(look(loop))
        if loop.status.state == "idle" or len(seen) >= limit:
            loop.stop()
            return
        clock.t = max(clock.t, until)

    loop.sleep_until = sleep_until
    loop.executor.execute(loop, conn)
    return seen


# ── X: one Oracle never pulled (YOURS) and one owed new posts (NEW_POSTS) ─────────

PROFILE = {"data": {"user": {"result": {"__typename": "User", "rest_id": "99",
                                        "core": {"screen_name": "carol", "name": "Carol"}}}}}
EMPTY_TIMELINE = {"data": {"user": {"result": {"__typename": "User", "timeline": {"timeline": {
    "instructions": [{"type": "TimelineAddEntries", "entries": []}]}}}}}}


class FakeX:
    """x.com for one account, at the transport's edge. `state` is what the account is in (`ok`,
    `locked`, `signed_out` or `rate_window`) until `clears`, when it is `ok` again. The real
    transport words each refused request (`refusal`), so the loop sees the exceptions it sees in
    production."""

    refusal = x_local.LocalXTransport.refusal

    def __init__(self, clock):
        self.clock, self.state, self.clears, self.sent = clock, "ok", None, []

    def request(self, request):
        self.sent.append((self.clock(), request.op))
        if self.clears is not None and self.clock() >= self.clears:
            self.state = "ok"
        if self.state == "locked":
            return XResponse(200, LOCKED)
        if self.state == "signed_out":
            return XResponse(401, None, text='{"errors":[{"code":32}]}')
        if self.state == "rate_window":
            return XResponse(429, None, rate_limit=(0, self.clears))
        return XResponse(200, PROFILE if request.op == "UserByScreenName" else EMPTY_TIMELINE)

    def discover_query_id(self, op, page_url):
        return "qid"

    def viewer_id(self):
        return None


@pytest.fixture()
def x(monkeypatch, clock):
    fake = FakeX(clock)
    monkeypatch.setattr(sessions, "x_session", lambda referer: XClient(fake))
    monkeypatch.setattr(query_ids, "resolve", lambda op, **kw: "qid")
    return fake


def _x_picks(conn, clock):
    """Two asked Oracles: Ada never pulled (owed her history, YOURS), Bo pulled four days ago,
    past X's refresh time, with his history held (owed only new posts, NEW_POSTS)."""
    now = clock.dt()
    for handle, cols in (("ada", {}),
                         ("bo", {"last_pulled_at": (now - timedelta(days=4)).isoformat(),
                                 "covered_from": (now - timedelta(days=400)).isoformat()})):
        cid = f"x:user:{handle}"
        roster.upsert_oracle(conn, cid, name=handle.title())
        registry.upsert_source(conn, registry.SourceRow(cid, "x", handle))
        asks.record_ask(conn, cid, x_from=now - timedelta(days=30), now=now - timedelta(days=2))
        conn.execute("UPDATE oracle_asks SET discovered_at=? WHERE canonical_id=?",
                     (now.isoformat(), cid))
        for k, v in cols.items():
            conn.execute(f"UPDATE oracle_sources SET {k}=? WHERE canonical_id=?", (v, cid))
    conn.commit()


def _x_rows(conn):
    return [dict(r) for r in conn.execute(
        "SELECT source_key, failures, last_status, retry_at, last_error, last_pulled_at "
        "FROM oracle_sources WHERE source_type='x' ORDER BY source_key")]


def _x_look(conn, x, clock):
    def look(loop):
        picks = milestones.for_picks(conn, now=clock.dt())
        return SimpleNamespace(
            t=clock(), state=loop.status.state, cause=loop.status.cause,
            until=loop.status.until, requests=len(x.sent),
            stuck=[p.get("stuck") for p in picks],
            waiting=milestones.waiting_on(conn, picks, now=clock.dt()),
            rows=_x_rows(conn))
    return look


def _no_item_charged(rows):
    return all(not r["failures"] and r["retry_at"] is None and r["last_error"] is None
               for r in rows)


def test_a_three_day_lock_pauses_x_hourly_charges_no_one_and_recovers_on_unlock(conn, x, clock):
    """X locked: the whole X quota pauses (every class: Ada's history and Bo's new posts alike),
    one request an hour asks again, nobody is charged or given up across three days, `progress`
    says stuck with the unlock step and never a time, and once unlocked both pull and the
    stuck clears."""
    _x_picks(conn, clock)
    x.state, x.clears = "locked", T0 + 3 * 24 * HOUR      # unlocked at x.com three days on
    loop = loops.x_timeline_loop(clock=clock)
    look = _x_look(conn, x, clock)
    told_while_locked = []

    def watching(lp):
        seen = look(lp)
        if not told_while_locked and seen.cause:
            told_while_locked.append(told.completion_notice(conn))
        return seen

    seen = _drive(loop, conn, clock, look=watching)

    locked = [s for s in seen if s.cause == "refused:x:locked"]
    assert len(locked) == 72                    # the first, then every hour for three days
    assert all(s.state == "paused" and s.until == s.t + HOUR for s in locked)
    # One request per pause, on whichever unit came up; nothing else asked X meanwhile.
    assert [s.requests for s in locked] == list(range(1, len(locked) + 1))
    assert all(_no_item_charged(s.rows) for s in locked)
    # Ada's history is a milestone still owed, so she is stuck; Bo owes only a refresh, which
    # `progress` never promised, so he reads as in.
    assert all(s.stuck == [{"cause": "x:locked", "step": "unlock the account at x.com"}, None]
               for s in locked)
    assert all(s.waiting is None for s in locked)
    rider = told_while_locked[0]["message"]
    assert ("Ada's posts can't come in: the user's X account is locked. Unlock it at x.com, "
            "then ask again.") in rider

    after = seen[len(locked):]
    assert after and after[-1].state == "idle"
    assert all(s.cause is None or not s.cause.startswith("refused:") for s in after)
    done = after[-1]
    assert _no_item_charged(done.rows)
    assert all(r["last_pulled_at"] >= datetime.fromtimestamp(x.clears, timezone.utc).isoformat()
               for r in done.rows)                       # both pulled once X answered
    assert done.stuck == [None, None]
    assert loop_state.read_state(X)["cause"] is None


def test_a_signed_out_session_pauses_x_and_recovers_once_reconnected(conn, x, clock):
    """X signed out: the quota pauses on `x_session` and asks again every 15 minutes, each time
    with the cookies read afresh; nobody is charged; `progress` says stuck with the reconnect
    step and no time; reconnected, both pull and the stuck clears."""
    _x_picks(conn, clock)
    x.state, x.clears = "signed_out", T0 + 2 * HOUR          # reconnected two hours on
    loop = loops.x_timeline_loop(clock=clock)
    seen = _drive(loop, conn, clock, look=_x_look(conn, x, clock))

    out = [s for s in seen if s.cause == "x_session"]
    assert len(out) == 8                                     # the first, then every 15 minutes
    assert all(s.state == "paused" and s.until == s.t + retries.PAUSED_RECHECK_S for s in out)
    assert [s.requests for s in out] == list(range(1, 9))
    assert all(_no_item_charged(s.rows) for s in out)
    assert all(s.stuck == [{"cause": "x_session", "step": "onboard(source='x')"}, None]
               for s in out)
    assert all(s.waiting is None for s in out)
    assert "X needs reconnecting before more of Ada's posts can come in." in (
        told._since_you_looked([{"milestone": "stuck", "name": "Ada", **out[0].stuck[0]}]))

    done = seen[-1]
    assert done.state == "idle" and done.stuck == [None, None] and _no_item_charged(done.rows)
    assert all(r["last_pulled_at"] >= datetime.fromtimestamp(x.clears, timezone.utc).isoformat()
               for r in done.rows)


def test_a_spent_rate_window_waits_for_its_reset_without_asking_and_then_runs_on(conn, x, clock):
    """X's 15-minute window spent: the quota waits for the reset X announced, asks nothing
    meanwhile (the meter refuses locally), `progress` says `waiting_on` that instant and nothing
    is stuck; after the reset both pull."""
    _x_picks(conn, clock)
    x.state, x.clears = "rate_window", T0 + 600
    loop = loops.x_timeline_loop(clock=clock)
    seen = _drive(loop, conn, clock, look=_x_look(conn, x, clock))

    spent = [s for s in seen if s.cause == "quota_spent"]
    assert len(spent) == 1 and spent[0].requests == 1       # the 429, and nothing until the reset
    s = spent[0]
    assert (s.state, s.until) == ("waiting", x.clears + retries.RESET_GRACE_S)
    assert s.stuck == [None, None] and _no_item_charged(s.rows)
    assert s.waiting == {"source": "x", "until": datetime.fromtimestamp(
        x.clears + retries.RESET_GRACE_S, timezone.utc).isoformat()}

    done = seen[-1]
    assert done.state == "idle" and _no_item_charged(done.rows)
    assert all(r["last_pulled_at"] >= datetime.fromtimestamp(x.clears, timezone.utc).isoformat()
               for r in done.rows)


# ── OpenAlex: one Oracle's papers, beside another platform's work ──────────────────

class _Ready:
    """A retry store that keeps nothing: the other platform's units never fail here."""

    def read(self, _row):
        return Retry()

    def write(self, *_a):
        raise AssertionError("the other platform's work is never charged")

    def clear(self, *_a):
        pass


class OtherPlatform:
    """Another web platform's owed work, one unit an hour: it must run on while OpenAlex waits."""
    name, quota, klass, floor = "blog", WEB, NEW_POSTS, 0

    def __init__(self, clock, count):
        self.clock, self.left, self.ran = clock, count, []
        self.next_at = clock()

    def candidates(self, conn, now):
        if self.left and now.timestamp() >= self.next_at:
            yield Unit(f"post{self.left}", item=Item(_Ready(), ("p",), Retry(), "blog:example.com"),
                       host="example.com")

    def next_unit(self, conn, now):
        return next(iter(self.candidates(conn, now)), None)

    def fetch(self, conn, unit, ctx):
        self.ran.append(self.clock())
        self.left -= 1
        self.next_at = self.clock() + HOUR
        return None

    def record(self, conn, unit, fetched):
        return Outcome("saved")

    def next_due(self, conn, now):
        return datetime.fromtimestamp(self.next_at, timezone.utc) if self.left else None


class FakeOpenAlex:
    """api.openalex.org at the transport's edge: the 429 recorded on 2026-09-12 (anonymous, with
    `Retry-After`) until `clears`, then an empty works list."""

    def __init__(self, clock, retry_after):
        self.clock, self.sent = clock, []
        self.clears = clock() + retry_after
        self.retry_after = retry_after

    def __call__(self, _send, url, **_kw):
        self.sent.append(self.clock())
        if self.clock() < self.clears:
            body = {"error": "Rate limit exceeded",
                    "message": "Insufficient budget. This request costs $0.0001 but you only have "
                               "$0 remaining. Resets at midnight UTC."}
            return SimpleNamespace(status_code=429, headers={"Retry-After": str(self.retry_after)},
                                   json=lambda: body, text=json.dumps(body))
        body = {"results": [], "meta": {"next_cursor": None}}
        return SimpleNamespace(status_code=200, headers={}, json=lambda: body,
                               content=json.dumps(body).encode(), raise_for_status=lambda: None)


@pytest.fixture()
def openalex(monkeypatch, clock):
    import time as real_time
    from pipeline import circuit_breaker
    from pipeline.platforms.papers import openalex as openalex_client
    fake = FakeOpenAlex(clock, retry_after=6 * HOUR)
    monkeypatch.setattr(paper_registry, "host_request", fake)
    monkeypatch.setattr(openalex_client, "openalex_headers", lambda: {})      # no key
    clocked = SimpleNamespace(time=clock, monotonic=real_time.monotonic, sleep=lambda _s: None)
    monkeypatch.setattr(paper_registry, "time", clocked)
    monkeypatch.setattr(circuit_breaker, "time", clocked)
    return fake


def _papers_pick(conn, clock):
    now = clock.dt()
    cid = "x:user:cy"
    roster.upsert_oracle(conn, cid, name="Cy")
    registry.upsert_source(conn, registry.SourceRow(cid, "openalex", "A1"))
    asks.record_ask(conn, cid, x_from=None, web_from=windows.ALL_TIME,
                    scholar_from=windows.ALL_TIME, now=now - timedelta(minutes=5))
    conn.execute("UPDATE oracle_asks SET discovered_at=? WHERE canonical_id=?",
                 (now.isoformat(), cid))
    conn.commit()
    return cid


def _web_rows(conn):
    return ([dict(r) for r in conn.execute(
                "SELECT failures, last_status, retry_at, last_error, last_pulled_at "
                "FROM oracle_sources WHERE source_type='openalex'")]
            + [dict(r) for r in conn.execute(
                "SELECT failures, status AS last_status, retry_at, last_error, NULL AS "
                "last_pulled_at FROM archive_units")])


def test_a_spent_openalex_allowance_pauses_only_openalex_until_it_resets(conn, openalex, clock):
    """OpenAlex's free daily allowance spent: only OpenAlex pauses, until the instant its refusal
    gave; the other platform runs on; OpenAlex is not asked again before then; no task is
    charged; `progress` says stuck with the key step and that instant, from the first refusal;
    after it, the papers come in and the stuck clears."""
    cid = _papers_pick(conn, clock)
    other = OtherPlatform(clock, 3)
    outages = Outages(PLATFORM_PAUSES_S)
    loop = loops.web_loop(outages, [other], meter=lambda: None, clock=clock)

    def look(lp):
        pick = milestones.for_picks(conn, [cid], now=clock.dt())[0]
        return SimpleNamespace(t=clock(), state=lp.status.state, requests=len(openalex.sent),
                               paused=outages.until.get("openalex"), stuck=pick.get("stuck"),
                               archives=pick["archives"], rows=_web_rows(conn))

    seen, rider = [], []

    def sleep_until(until):
        seen.append(look(loop))
        if not rider and seen[-1].stuck:
            rider.append(told.completion_notice(conn)["message"])
        if loop.status.state == "idle" and (until is None or clock() >= openalex.clears):
            loop.stop()
            return
        clock.t = max(clock.t, until)

    loop.sleep_until = sleep_until
    loop.executor.execute(loop, conn)

    resets = openalex.clears
    waiting = [s for s in seen if s.t < resets]
    assert waiting and all(s.requests == 1 for s in waiting)  # one 429, then nothing until reset
    assert all(s.paused is not None and s.paused.timestamp() == resets for s in waiting)
    assert other.ran == [T0, T0 + HOUR, T0 + 2 * HOUR]          # the blog ran on, on its own time
    assert all(_no_item_charged(s.rows) for s in waiting)
    assert all(s.archives is False for s in waiting)
    expected = {"cause": "openalex:daily_limit",
                "step": "add a free OpenAlex key: onboard(start='openalex')",
                "until": datetime.fromtimestamp(resets, timezone.utc).isoformat()}
    assert all(s.stuck == expected for s in waiting)
    assert loop_state.read_state(WEB) is None or loop_state.read_state(WEB)["cause"] is None
    assert ("Cy's papers wait for OpenAlex's free daily allowance, which resets at midnight UTC; "
            "a free OpenAlex key (onboard(start='openalex')) raises it.") in rider[0]

    done = seen[-1]
    assert done.t >= resets and done.requests == 2           # asked again once, at the reset
    assert done.stuck is None and done.archives is True and _no_item_charged(done.rows)


def test_a_wake_after_the_unlock_asks_x_at_once_not_at_the_hour(conn, x, clock):
    """The user unlocks ten minutes into the hour's pause and asks: `progress` wakes the
    scrapers (`asks.wake`), and the woken loop asks X then, not at the hour, and pulls."""
    _x_picks(conn, clock)
    x.state = "locked"
    loop = loops.x_timeline_loop(clock=clock)
    look = _x_look(conn, x, clock)
    seen = []

    def sleep_until(until):
        seen.append(look(loop))
        if loop.status.state == "idle":
            loop.stop()
        elif len(seen) == 1:                       # the hour's pause, cut short by the wake
            clock.t += 600
            x.state = "ok"
            loop.wake()
        else:
            clock.t = max(clock.t, until)

    loop.sleep_until = sleep_until
    loop.executor.execute(loop, conn)

    assert seen[0].cause == "refused:x:locked" and seen[0].until == T0 + HOUR
    assert x.sent[1][0] == T0 + 600                # asked again at the wake
    done = seen[-1]
    assert done.state == "idle" and done.stuck == [None, None] and _no_item_charged(done.rows)


def test_a_key_stored_mid_pause_brings_the_papers_in_at_once_not_at_the_reset(
        conn, openalex, clock, monkeypatch):
    """The scrapers are running, OpenAlex paused on the free allowance until its reset hours away.
    The user stores a key (`onboard(start='openalex')`), which wakes the scrapers with a request:
    the paused platform is asked again at once, with the key, and the papers come in. Work that
    another loop merely left behind wakes the pool without asking OpenAlex anything."""
    from pipeline.platforms.papers import openalex as openalex_client
    cid = _papers_pick(conn, clock)
    outages = Outages(PLATFORM_PAUSES_S)
    loop = loops.web_loop(outages, meter=lambda: None, clock=clock)
    keyed = []
    monkeypatch.setattr(openalex_client, "openalex_headers",
                        lambda: {"Authorization": "Bearer oa_k"} if keyed else {})
    spent_until = openalex.clears
    seen = []

    def sleep_until(until):
        seen.append((clock(), len(openalex.sent)))
        pick = milestones.for_picks(conn, [cid], now=clock.dt())[0]
        if pick["archives"] is True:
            loop.stop()
        elif len(seen) == 1:                 # paused on the refusal: another loop's work lands
            clock.t += 600
            loop.wake()
        elif len(seen) == 2:                 # still paused; the key is stored, and asked for
            clock.t += 600
            keyed.append(True)
            openalex.clears = clock()        # OpenAlex answers a keyed request
            openalex_client.OpenAlexClient().forget_refusal()
            loop.wake(asked=True)
        else:
            clock.t = max(clock.t, until)

    loop.sleep_until = sleep_until
    loop.executor.execute(loop, conn)

    assert seen[0][1] == 1 and seen[1][1] == 1           # the work-left wake asked nothing
    assert openalex.sent[1] == T0 + 1200 < spent_until   # asked again at the key, not the reset
    assert milestones.for_picks(conn, [cid], now=clock.dt())[0].get("stuck") is None
