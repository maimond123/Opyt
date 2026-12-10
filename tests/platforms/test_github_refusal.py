"""GitHub's search limit spent, kept with its reason: the rate-limit answer becomes `Refused`, the
breaker keeps it, `look` says it with the step to connect GitHub, and connecting GitHub through
`onboard(start='github')` makes the very next search go out signed in.

The answer is GitHub's documented one for a spent search limit (not recorded from a live
response): 403 with `x-ratelimit-remaining: 0`, `x-ratelimit-reset` and a "rate limit" message.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from mcp_server import onboard_tools
from opyt_core import github_device, keys
from pipeline.look import lanes
from pipeline.look.github_candidates import GitHubAdapter
from pipeline.platforms.errors import Refused
from pipeline.platforms.github import search

NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
SPENT_BODY = json.dumps({
    "message": "API rate limit exceeded for 203.0.113.7. (But here's the good news: "
               "Authenticated requests get a higher rate limit. Check out the documentation for "
               "more details.)",
    "documentation_url": "https://docs.github.com/rest/overview/resources-in-the-rest-api"})


def _answer(status, body, headers=None):
    return SimpleNamespace(status_code=status, text=body, headers=headers or {},
                           json=lambda: json.loads(body),
                           raise_for_status=lambda: None if status < 400 else
                           (_ for _ in ()).throw(RuntimeError(f"HTTP {status}")))


FOUND = _answer(200, json.dumps({"items": [{"full_name": "ada/sema", "html_url":
                                           "https://github.com/ada/sema", "created_at":
                                           "2026-11-30T00:00:00Z", "stargazers_count": 3}]}))


@pytest.fixture()
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("OPYT_HOME", str(tmp_path))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(search, "_gh_breaker", None)    # a breaker of this home's own
    return tmp_path


@pytest.fixture()
def github(monkeypatch, home):
    """api.github.com: the search limit spent for a request with no token, until a minute from
    now (the real clock the breaker reads); found with one."""
    sent = []
    reset = time.time() + 60
    spent = _answer(403, SPENT_BODY, {"x-ratelimit-remaining": "0",
                                      "x-ratelimit-reset": str(reset)})

    def get(url, headers, params, timeout):
        signed_in = "Authorization" in headers
        sent.append(signed_in)
        return FOUND if signed_in else spent
    monkeypatch.setattr(search.requests, "get", get)
    return SimpleNamespace(sent=sent, reset=reset)


@pytest.mark.parametrize("status, body, headers, keyed, expected", [
    (403, SPENT_BODY, {"x-ratelimit-reset": "1796648400"}, False, ("rate_limit", 1796648400.0)),
    (429, SPENT_BODY, {"x-ratelimit-reset": "1796648400"}, True, ("key_rate_limit", 1796648400.0)),
    (403, '{"message": "You have exceeded a secondary rate limit."}', {"retry-after": "30"},
     False, ("rate_limit", NOW.timestamp() + 30)),
    (403, SPENT_BODY, {}, False, ("rate_limit", NOW.timestamp() + 60)),
    (403, '{"message": "Resource not accessible"}', {}, False, None),   # forbidden, not a limit
    (500, SPENT_BODY, {}, False, None),
])
def test_only_a_spent_rate_limit_is_a_refusal(status, body, headers, keyed, expected):
    got = search.rate_refusal(status, headers, body, keyed=keyed, now=NOW.timestamp())
    assert (None if got is None else (got.reason, got.until)) == expected


def test_a_spent_search_limit_is_refused_with_githubs_words_and_kept(github):
    client = search.GitHubApiClient(token="")
    with pytest.raises(Refused) as got:
        client.search_repos('"semaglutide" in:name,description')
    assert (got.value.source, got.value.reason, got.value.until) == ("github", "rate_limit",
                                                                     github.reset)
    assert "API rate limit exceeded" in got.value.detail
    for _ in range(4):                                   # the breaker opens on the fifth
        with pytest.raises(Refused):
            client.search_repos(f'"q{_}" in:name,description')
    with pytest.raises(Refused, match="rate_limit"):     # open: the same refusal, not asked
        client.search_repos('"later" in:name,description')
    assert len(github.sent) == 5


def test_a_signed_in_search_paces_for_the_signed_in_limit(home):
    assert GitHubAdapter(search.GitHubApiClient(token="")).min_interval_s == 6.0
    assert GitHubAdapter(search.GitHubApiClient(token="gho_x")).min_interval_s == 2.0


def test_connecting_github_after_a_refused_search_makes_the_very_next_search_signed_in(
        github, monkeypatch):
    """The user's way through a spent search limit: `look` says GitHub refused, with the step to
    connect it; they connect it (`onboard(start='github')`); the same search, run again at once,
    goes out signed in and answers, even though the refused spellings had opened the breaker."""
    rows = [{"name": "semaglutide", "text": t, "sources": ["github"], "context": []}
            for t in ("semaglutide", "Rybelsus", "oral semaglutide", "Wegovy pill", "orforglipron")]

    def look():
        adapter = GitHubAdapter()
        monkeypatch.setattr(type(adapter), "min_interval_s", property(lambda self: 0.0))
        found = lanes.search(rows, {"github": adapter}, since=NOW, now=NOW, limit=5,
                             budget_s=30)
        return [found[(r["text"], "github")] for r in rows]

    first = look()
    assert all(s["status"] == "refused" and s["reason"] == "github:rate_limit"
               and s["step"] == "connect GitHub for three times the limit: "
                                "onboard(start='github')" for s in first)
    assert github.sent == [False] * 5                    # five refused: the breaker is open

    monkeypatch.setattr(github_device, "pending", lambda: {"device_code": "d"})

    def approved():
        keys.set_key("GITHUB_TOKEN", "gho_new")
        return {"status": "stored"}
    monkeypatch.setattr(github_device, "finish", approved)
    m = SimpleNamespace(tools={})
    m.tool = lambda **kw: (lambda fn: m.tools.setdefault(fn.__name__, fn))
    onboard_tools.register_onboard_tools(m)
    connected = m.tools["onboard"](start="github")
    assert connected["status"] == "ok"
    assert "run again now the search GitHub refused" in connected["message"]

    again = look()
    assert all(isinstance(s, list) for s in again)      # answered: no refusal, no failure
    assert github.sent == [False] * 5 + [True] * 5       # every spelling went out signed in
