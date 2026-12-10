"""`search(count=True)`: the counting mode that replaced the `aggregate` tool.

Through the real server, so what is pinned is what a host receives. The counts themselves are
`reads.kb_aggregate`'s, tested in `test_entry.py`, `test_date_filter.py` and
`test_corpus_census.py`; this file pins that the tool answers exactly that for the same filters,
counts every match rather than the top `k`, resolves `who` with search's resolver, and refuses a
call that mixes the two modes' arguments.
"""
from __future__ import annotations

import pytest
from fastmcp.exceptions import ToolError

from pipeline.kb import schema
from pipeline.kb.ingest_common import snapshot_hash, store_atom
from pipeline.retrieval import reads
from tests import mcp_session
from tests.kb.test_entry import _cross_platform_person, _seed


@pytest.fixture()
def mcp(kb_home):
    return mcp_session.session()


def _count(mcp, **args) -> dict:
    """The answer without what rides on it: riders are `test_server_riders_pins.py`'s."""
    out = mcp.call("search", count=True, **args)
    out.pop("offer", None)
    out["notices"] = [n for n in out["notices"] if n["code"] != "pull_finished"]
    return out


def _many(conn, n: int) -> None:
    for i in range(n):
        snap = f"framework number {i}"
        store_atom(conn, dict(
            atom_id=f"x:{100 + i}", source_type="x", what_kind="opinion", who_id="x:user:9",
            when_ts=f"2026-05-{i + 1:02d}", when_precision="day", about_entities=[],
            source_url=f"https://e/{i}", raw_hash=snapshot_hash(snap), description=f"d{i}",
            payload={}, entry_mode="user-saved"), snap)
    conn.commit()


@pytest.mark.parametrize("filters, scope", [
    ({}, {}),
    ({"tags": ["ai-agents"]}, {"tags": ["ai-agents"]}),
    ({"source_type": "x", "date_from": "2024"}, {"source_type": "x", "date_from": "2024"}),
    ({"who_id": ["github:root"]}, {"who_id": ["github:root"]}),
    ({"source_type": "substack"}, {"source_type": "substack"}),       # matches nothing
])
def test_a_count_answers_what_aggregate_answered_for_the_same_filters(mcp, filters, scope):
    conn = schema.connect(); _seed(conn); conn.close()
    got, want = _count(mcp, **filters), reads.kb_aggregate(scope)
    for key in ("total", "by_what_kind", "by_source_type", "trusted_atoms", "top_entities",
                "recent_descriptions", "notices"):
        assert got.get(key) == want.get(key), key


def test_a_count_covers_every_match_not_the_top_k(mcp):
    conn = schema.connect(); _many(conn, 20); conn.close()
    assert _count(mcp, k=3)["total"] == 20
    assert _count(mcp, date_from="2026-05-11")["total"] == 10


def test_a_count_resolves_who_as_a_search_does(mcp):
    """Handle resolution is search's resolver, reached with no second call for the ids."""
    conn = schema.connect(); _seed(conn); _cross_platform_person(conn); conn.close()
    got = _count(mcp, who="@root")
    assert got["total"] == 2                                   # both platforms' atoms
    assert got["resolved_who"][0]["who_ids"]

    nobody = _count(mcp, who="@nobody")
    assert nobody["total"] == 0 and nobody["resolved_who"] == []
    assert [n["code"] for n in nobody["notices"]] == ["who_unresolved", "scope_matched_nothing"]


def test_a_count_without_who_carries_no_resolution_key(mcp):
    conn = schema.connect(); _seed(conn); conn.close()
    assert "resolved_who" not in _count(mcp)


def test_a_count_narrows_by_entry_mode_and_counts_every_mode_without_it(mcp):
    """A count is what the library holds, an older library's topic finds included: `share`
    tells the user how many items it would upload from this count, and the export uploads
    every one."""
    conn = schema.connect(); _seed(conn)
    conn.execute("UPDATE atoms SET entry_mode = 'frontier' WHERE atom_id = 'x:1'")
    conn.commit(); conn.close()
    assert _count(mcp)["total"] == 3
    assert _count(mcp, entry_mode="frontier")["total"] == 1


def test_a_count_of_an_empty_store_is_zero_not_an_error(mcp):
    got = _count(mcp, date_from="2026-12-03")
    assert got["total"] == 0


def test_sample_rides_a_count(mcp):
    conn = schema.connect(); _many(conn, 10); conn.close()
    assert _count(mcp, sample=4)["corpus_sample"]["sampled"] == 4


@pytest.mark.parametrize("args, fix", [
    ({"count": True, "query": "framework"}, "Drop `query` to count"),
    ({"query": "framework", "sample": 5}, "Add count=True, or drop `sample`"),
    ({}, "or count=True"),
])
def test_a_call_that_mixes_the_modes_is_refused_with_the_fix(mcp, args, fix):
    with pytest.raises(ToolError, match=fix):
        mcp.call("search", **args)
