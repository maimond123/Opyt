"""`refusals.meaning`: one test per row of its table, from plain values; and `Refused`'s note,
which the breaker keeps as text."""
from __future__ import annotations

import pytest

from pipeline import refusals
from pipeline.ingestion.utils import SyncAuthError
from pipeline.platforms.errors import Refused, SourceError
from pipeline.platforms.x.rate import XRateLimited

MIDNIGHT = 1_800_028_800.0


def test_a_locked_x_account_says_so_and_never_clears_by_itself():
    m = refusals.meaning(Refused("x", "locked", None, "this account is temporarily locked"))
    assert (m.source, m.reason, m.until, m.whole_source) == ("x", "locked", None, True)
    assert "locked" in m.says and m.step == "unlock the account at x.com"
    assert m.cause == "refused:x:locked"


def test_openalexs_spent_free_allowance_offers_a_key_and_clears_when_it_resets():
    m = refusals.meaning(Refused("openalex", "daily_limit", MIDNIGHT, "Insufficient budget"))
    assert m.until == MIDNIGHT and m.whole_source
    assert "midnight UTC" in m.says and "onboard(start='openalex')" in m.step


def test_a_keyed_openalex_allowance_spent_offers_no_key():
    m = refusals.meaning(Refused("openalex", "key_daily_limit", MIDNIGHT))
    assert m.step is None and "key" in m.says


def test_a_dead_x_session_and_a_spent_x_window_keep_their_meaning():
    signed_out = refusals.meaning(SyncAuthError("401"))
    assert (signed_out.reason, signed_out.step) == ("signed_out", "onboard(source='x')")
    window = refusals.meaning(XRateLimited("spent", reset_at=MIDNIGHT))
    assert (window.reason, window.until, window.step) == ("rate_window", MIDNIGHT, None)


@pytest.mark.parametrize("exc", [RuntimeError("boom"), SourceError("arxiv request failed"),
                                 Refused("github", "rate_limited", None)])
def test_anything_it_does_not_name_is_no_refusal(exc):
    assert refusals.meaning(exc) is None


# GitHub's search runs only inside `look`, which says its refusal in its own answer: no pull in
# the background meets it, so it never becomes a pick's `stuck` (2026-12-07).
LOOK_ONLY = {"github:rate_limit", "github:key_rate_limit"}


def test_every_named_refusal_a_pull_can_meet_has_a_rider_sentence():
    assert set(refusals.WORDS) - LOOK_ONLY <= set(refusals.STUCK_WORDS)
    assert all("{who}" in line for line in refusals.STUCK_WORDS.values())


def test_a_pause_cause_names_its_refusal_and_no_other_cause_does():
    assert refusals.from_cause("refused:openalex:daily_limit") == "openalex:daily_limit"
    assert refusals.from_cause("x_session") is None and refusals.from_cause(None) is None


def test_a_refusal_survives_the_breakers_text_and_other_text_is_none():
    r = Refused("openalex", "daily_limit", MIDNIGHT, "Insufficient budget")
    back = Refused.from_note(r.note())
    assert (back.source, back.reason, back.until, back.detail) == (
        "openalex", "daily_limit", MIDNIGHT, "Insufficient budget")
    assert isinstance(back, SourceError)
    assert Refused.from_note("RateLimited: HTTP 429 from api.openalex.org") is None
    assert Refused.from_note(None) is None
