"""What is new: `search` with a date range and no query
(docs/plans/2026-12-06-delete-latest-and-watch.md).

It replaced `latest`. New means recently PUBLISHED (`when_ts`), not recently arrived, so an
Oracle's back catalogue landing today does not flood the answer. Through the real server, the
path a host takes, and through `run_kb_search` for the refusal's own sentence.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastmcp.exceptions import ToolError

from mcp_server import offers
from mcp_server.rider_rules import Call
from pipeline.kb import schema
from pipeline.retrieval import reads
from pipeline.retrieval.engine import search_atoms
from tests import mcp_session
from tests.kb.test_search_envelope import _add

TODAY = date.today()


def _day(days_ago: int) -> str:
    return (TODAY - timedelta(days=days_ago)).isoformat()


@pytest.fixture()
def store(kb_home):
    """Every atom here arrived today. Two were published this week; one is backfill, published
    years ago and pulled in with its author's archive today."""
    conn = schema.connect()
    _add(conn, "x:new", "x", "opinion", "x:user:1", [], "a post from yesterday",
         entry_mode="user-saved", when_ts=_day(1))
    _add(conn, "substack:mid", "substack", "opinion", "substack:a", [], "an essay this week",
         when_ts=_day(2))
    _add(conn, "substack:old", "substack", "opinion", "substack:a", [], "an essay from 2019",
         when_ts="2019-03-01")
    conn.close()


def test_a_date_range_with_no_query_is_the_newest_items_and_leaves_backfill_out(store):
    search = mcp_session.session().tools()["search"]

    out = search(date_from=_day(3))

    assert [h["atom_id"] for h in out["hits"]] == ["x:new", "substack:mid"]
    assert all(h["cite"] and h["cite"].startswith("[") for h in out["hits"])
    assert out["hits"][0]["snippet"] == "a post from yesterday"     # the opening of its text
    assert out["trace"]["fts_query"] is None


def test_the_usual_filters_narrow_it(store):
    search = mcp_session.session().tools()["search"]

    assert [h["atom_id"] for h in search(date_from="2000", source_type="substack")["hits"]] == [
        "substack:mid", "substack:old"]
    assert [h["atom_id"] for h in search(date_from="2000", entry_mode=["user-saved"])["hits"]] == [
        "x:new"]


def test_a_blank_query_is_no_query(store):
    out = reads.run_kb_search("  ", date_from=_day(3))
    assert [h["atom_id"] for h in out["hits"]] == ["x:new", "substack:mid"]


def test_k_cuts_the_newest_and_says_how_many_more_there_were(store):
    out = reads.run_kb_search(None, date_from="2000", k=1)
    assert [h["atom_id"] for h in out["hits"]] == ["x:new"]
    truncated = next(n for n in out["notices"] if n["code"] == "results_truncated")
    assert truncated["ranked"] == 3


def test_neither_a_query_nor_a_date_is_refused_in_one_sentence(store):
    with pytest.raises(ValueError) as refused:
        reads.run_kb_search(None, who="@someone")
    assert str(refused.value) == reads.NO_QUERY
    assert str(refused.value).count(". ") == 0 and str(refused.value).endswith(".")

    with pytest.raises(ToolError, match="Pass `query`"):
        mcp_session.session().call("search")


def test_the_recent_arm_orders_by_publication_date_with_a_stable_tie(kb_home):
    conn = schema.connect()
    for atom_id in ("x:b", "x:a", "x:c"):
        _add(conn, atom_id, "x", "opinion", "x:user:1", [], atom_id, when_ts="2026-01-01")
    run = search_atoms(conn, None, date_from="2025-01-01", k=8)
    conn.close()
    assert [h.atom_id for h in run.hits] == ["x:a", "x:b", "x:c"]


def test_no_query_makes_no_subject_offer(store):
    """The offers measure a subject from the query's words; with none there is no subject."""
    conn = schema.connect()
    try:
        facts = offers._gather(conn, Call("search", {"query": None, "k": 8}), {"hits": [1, 2]})
    finally:
        conn.close()
    assert facts.subject is None and facts.hits == 2
