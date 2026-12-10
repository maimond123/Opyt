"""OpenAlex's spent daily allowance, kept with its reason: the 429 becomes `Refused`, the persisted
breaker opens on it and keeps it, and every later ask while it holds says why, including `look`
and the archives pull. The 429 is the one recorded live on 2026-09-12 (anonymous), in
docs/plans/2026-09-12-paper-url-coverage-and-the-openalex-budget.md."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from pipeline.circuit_breaker import CircuitBreaker
from pipeline.look import lanes
from pipeline.look.openalex_candidates import OpenAlexAdapter
from pipeline.oracles.sources.archive.openalex import OpenAlex as OpenAlexArchive
from pipeline.platforms.errors import Refused, SourceError
from pipeline.platforms.papers import openalex
from pipeline.platforms.papers import registry as paper_registry

SPENT = SimpleNamespace(
    status_code=429, headers={"X-RateLimit-Limit": "1000", "Retry-After": "68682"},
    json=lambda: {"error": "Rate limit exceeded",
                  "message": "Insufficient budget. This request costs $0.0001 but you only have "
                             "$0 remaining. Resets at midnight UTC. Need more? Add funds at "
                             "https://openalex.org/pricing",
                  "costUsd": 0.0001, "creditsRequired": 1, "dailyRemainingUsd": 0})
NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)


@pytest.fixture()
def breaker(tmp_path):
    return CircuitBreaker(openalex.BREAKER_HOST, threshold=3, cooldown=900.0,
                          db_path=tmp_path / "circuit_breaker.db")


@pytest.fixture()
def spent(monkeypatch):
    sent = []
    monkeypatch.setattr(paper_registry, "host_request",
                        lambda _send, url, **kw: sent.append(kw.get("headers")) or SPENT)
    return sent


def _search(breaker, headers=None):
    return paper_registry.call_get(breaker, f"{openalex._OPENALEX_API}?filter=x",
                                   headers=headers)


def test_a_spent_free_allowance_is_refused_until_retry_after_with_openalexs_words(spent, breaker):
    before = time.time()
    with pytest.raises(Refused) as got:
        _search(breaker)
    r = got.value
    assert isinstance(r, SourceError)
    assert (r.source, r.reason) == ("openalex", "daily_limit")
    assert before + 68682 <= r.until <= time.time() + 68682
    assert "Resets at midnight UTC" in r.detail


def test_a_keyed_request_spent_is_the_keys_allowance(spent, breaker):
    with pytest.raises(Refused) as got:
        _search(breaker, headers={"Authorization": "Bearer k"})
    assert got.value.reason == "key_daily_limit"


def test_without_retry_after_it_clears_at_the_next_midnight_utc():
    noon = datetime(2026, 12, 7, 12, tzinfo=timezone.utc).timestamp()
    assert paper_registry.budget_until(None, noon) == datetime(
        2026, 12, 8, tzinfo=timezone.utc).timestamp()
    assert paper_registry.budget_until("60", noon) == noon + 60


def test_the_breaker_opens_on_the_refusal_and_keeps_saying_it_without_asking(spent, breaker):
    for _ in range(3):
        with pytest.raises(Refused):
            _search(breaker)
    assert len(spent) == 3 and not breaker.peek()
    with pytest.raises(Refused) as again:               # open: no request, the same refusal
        _search(breaker)
    assert len(spent) == 3 and again.value.reason == "daily_limit"
    assert OpenAlexAdapter(breaker=breaker).refusal().reason == "daily_limit"


def test_a_breaker_open_on_anything_else_keeps_todays_words(monkeypatch, breaker):
    def timeout(*_a, **_kw):
        raise TimeoutError("timed out")
    monkeypatch.setattr(paper_registry, "host_request", timeout)
    monkeypatch.setattr(paper_registry, "log", lambda _m: None)
    for _ in range(3):
        with pytest.raises(SourceError):
            _search(breaker)
    with pytest.raises(SourceError, match="breaker open") as got:
        _search(breaker)
    assert not isinstance(got.value, Refused)
    assert OpenAlexAdapter(breaker=breaker).refusal() is None


def test_look_says_why_openalex_was_not_asked(spent, breaker):
    for _ in range(3):
        with pytest.raises(Refused):
            _search(breaker)
    rows = [{"name": "orforglipron", "text": "orforglipron", "sources": ["openalex"],
             "context": []}]
    found = lanes.search(rows, {"openalex": OpenAlexAdapter(breaker=breaker)}, since=NOW,
                         now=NOW, limit=5, budget_s=5)
    status = found[("orforglipron", "openalex")]
    assert status["status"] == "refused" and status["reason"] == "openalex:daily_limit"
    assert "onboard(start='openalex')" in status["step"] and status["until"].endswith("Z")
    assert len(spent) == 3                               # and asked nothing to learn it


def test_the_archives_pull_raises_the_refusal_not_a_bare_open_breaker(spent, breaker):
    for _ in range(3):
        with pytest.raises(Refused):
            _search(breaker)
    ctx = SimpleNamespace(cache={"openalex": openalex.OpenAlexClient(breaker=breaker)})
    with pytest.raises(Refused, match="daily_limit"):
        OpenAlexArchive().page({"url": "A1"}, {"cursor": "*"}, ctx)
    assert len(spent) == 3                               # refused from the breaker, not asked


def test_a_key_added_after_a_refused_search_makes_the_very_next_search_with_it(
        monkeypatch, tmp_path):
    """The user's way through a spent free allowance: a live search is refused, with the step to
    add a free key; they add it (`onboard(start='openalex')`); the same search, run again at
    once, goes out with the key and answers. Before, the breaker the refused spellings had
    opened kept answering from the old refusal, still saying "add a free key", for 15 minutes."""
    from mcp_server import onboard_tools
    from opyt_core import key_page
    from pipeline.onboarding import optional_keys
    from pipeline.worker import job_queue

    monkeypatch.setenv("OPYT_HOME", str(tmp_path))
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    sent = []

    def openalex_api(_send, url, **kw):
        keyed = "Authorization" in (kw.get("headers") or {})
        sent.append(keyed)
        if not keyed:
            return SPENT
        body = b'{"results": [], "meta": {}}'
        return SimpleNamespace(status_code=200, content=body, raise_for_status=lambda: None)
    monkeypatch.setattr(paper_registry, "host_request", openalex_api)
    woken = []
    monkeypatch.setattr(job_queue, "request_now", lambda rail, **kw: woken.append(rail) or True)

    rows = [{"name": "oral semaglutide", "text": t, "sources": ["openalex"], "context": []}
            for t in ("oral semaglutide", "Rybelsus", "semaglutide tablet")]

    def look():
        found = lanes.search(rows, {"openalex": OpenAlexAdapter()}, since=NOW, now=NOW,
                             limit=5, budget_s=30)
        return [found[(r["text"], "openalex")] for r in rows]

    monkeypatch.setattr(OpenAlexAdapter, "min_interval_s", 0.0)
    first = look()
    assert all(s["status"] == "refused" and "onboard(start='openalex')" in s["step"]
               for s in first)
    assert sent == [False] * 3                         # three spellings: the breaker is open

    monkeypatch.setattr(key_page, "take", lambda: "oa_key")
    monkeypatch.setattr(optional_keys.requests, "get",
                        lambda url, headers, timeout: SimpleNamespace(status_code=200))
    m = SimpleNamespace(tools={})
    m.tool = lambda **kw: (lambda fn: m.tools.setdefault(fn.__name__, fn))
    onboard_tools.register_onboard_tools(m)
    stored = m.tools["onboard"](start="openalex")
    # The refusal forgotten may have been the background pull's alone: the host reruns a search
    # only if one was refused in its conversation, never one it would have to invent.
    assert stored["status"] == "ok" and "the papers waiting on it come in now" in stored["message"]
    assert ("Only if OpenAlex refused a search earlier in this conversation, run that search "
            "again now") in stored["message"]
    assert woken == ["scrapers"]                        # the paused papers are asked for too

    again = look()
    assert again == [[], [], []]                       # answered: no refusal, no failure
    assert sent == [False] * 3 + [True] * 3            # every spelling went out with the key
