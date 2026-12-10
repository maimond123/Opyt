"""A locked X account, read once in the one X request path: every X read raises `Refused`, never
an empty page or "no such handle". The body is the one X sent on 2026-12-05 (MCPtrace sessions
ad3f1b3f and 891070d4): HTTP 200, no data, one error with code 326."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

import pipeline.platforms.x.query_ids as query_ids
import pipeline.platforms.x.rate as x_rate
from pipeline.platforms.errors import Refused
from pipeline.platforms.x import originals, profile, search
from pipeline.platforms.x.contracts import XResponse
from pipeline.platforms.x.request import XClient, account_refusal

LOCKED = {"data": {}, "errors": [{
    "code": 326, "kind": "Permissions", "name": "AuthorizationError",
    "message": "Authorization: Denied by access control: To protect our users from spam and "
               "other malicious activity, this account is temporarily locked. Please log in to "
               "https://twitter.com to unlock your account.",
    "extensions": {"code": 326}, "bounce_location": "https://twitter.com/account/access"}]}


class _Transport:
    """Answers every request with one body, as x.com did for the locked account."""

    def __init__(self, body):
        self.body, self.sent = body, []

    def request(self, request):
        self.sent.append(request.op)
        return XResponse(200, self.body)

    def discover_query_id(self, op, page_url):
        return "qid"

    def refusal(self, action, op, response):
        return RuntimeError(f"{op}: {action}")

    def viewer_id(self):
        return None


@pytest.fixture()
def locked(monkeypatch):
    monkeypatch.setattr(x_rate, "refuse_if_spent", lambda op: None)
    monkeypatch.setattr(x_rate, "record_rate_values", lambda *a: None)
    monkeypatch.setattr(query_ids, "resolve", lambda op, **kw: "qid")
    return XClient(_Transport(LOCKED))


def test_search_raises_the_lock_not_a_missing_timeline(locked):
    with pytest.raises(Refused) as got:
        search.search_posts(locked, "x402")
    assert (got.value.source, got.value.reason, got.value.until) == ("x", "locked", None)
    assert "temporarily locked" in got.value.detail


def test_a_timeline_pull_raises_the_lock(locked):
    with pytest.raises(Refused, match="locked"):
        originals.fetch_user_originals(locked, "1", after=datetime(2026, 1, 1, tzinfo=timezone.utc))


def test_a_handle_lookup_raises_the_lock_instead_of_reading_as_no_such_handle(locked):
    with pytest.raises(Refused, match="locked"):
        profile.fetch_user_profile(locked, "dylan522p")


def test_a_read_that_does_not_tolerate_errors_raises_the_lock_too(locked):
    with pytest.raises(Refused, match="locked"):
        locked.graphql_get("Bookmarks", "qid", {}, {})


@pytest.mark.parametrize("errors, expected", [
    (LOCKED["errors"], "locked"),
    ([{"code": 37, "message": "partial"}, LOCKED["errors"][0]], "locked"),
    ([{"code": 37, "message": "a partial field error"}], None),
    ([{"message": "no code"}], None),
    (None, None),
    ("not a list", None),
])
def test_only_an_error_that_refuses_the_account_is_an_account_refusal(errors, expected):
    got = account_refusal(errors)
    assert (got[0] if got else None) == expected
