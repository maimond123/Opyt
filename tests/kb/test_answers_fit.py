"""Every answer fits the client, and a partial one says so first, through the path a host takes
(docs/plans/2026-12-07-answers-fit-the-client.md).

The real MCP server and client, riders included (`tests/mcp_session.py`), over a store holding a
text and a result list each several times what one answer holds, at the real limits.
"""
from __future__ import annotations

import json

from mcp_server import offers, rider_rules, riders
from mcp_server.rider_rules import Call
from pipeline import answer_size
from pipeline.kb import schema
from pipeline.oracles import candidates
from pipeline.retrieval import reads
from tests import mcp_session
from tests.kb.test_search_envelope import _add

LONG = "blog:example.com/a-very-long-essay"
# About 150,000 characters in paragraphs, like the longest essays in a real library.
ESSAY = "".join(f"Section {i}. " + "The argument goes on at some length about rollups. " * 12
                + "\n\n" for i in range(240))
WORD = "rollups"


def _store(hits: int = 0) -> None:
    conn = schema.connect()
    _add(conn, LONG, "blog", "opinion", "blog:example.com", ["essays"], ESSAY)
    for i in range(hits):
        _add(conn, f"x:{1000 + i}", "x", "opinion", f"x:user:{i}", ["crypto"],
             f"Post {i} on {WORD}: " + "a sentence about sequencers and proofs. " * 40)
    conn.close()


def _wire(answer: dict) -> int:
    return len(json.dumps(answer, separators=(",", ":"), ensure_ascii=False))


def test_a_long_text_opens_in_parts_that_fit_and_join_back(kb_home):
    _store()
    host = mcp_session.session()
    assert len(ESSAY) > 3 * answer_size.TEXT_PART

    text, offset, parts = "", 0, 0
    while offset is not None:
        got = host.call("open", atom_id=LONG, offset=offset)
        assert _wire(got) <= answer_size.CLIENT_MAX
        assert answer_size.size(reads.kb_open(LONG, offset=offset)) <= answer_size.BUDGET
        assert list(got)[:2] == ["part", "body_state"] and got["body_state"] == "partial"
        assert got["raw_offset"] == len(text) and got["raw_chars"] == len(ESSAY)
        text, offset, parts = text + got["raw"], got["next_offset"], parts + 1
    assert text == ESSAY and parts >= 4


def test_a_search_asked_for_more_than_fits_answers_what_fits_and_says_so(kb_home):
    _store(hits=120)
    host = mcp_session.session()
    got = host.call("search", query=WORD, k=100)

    assert _wire(got) <= answer_size.CLIENT_MAX
    assert 0 < len(got["hits"]) < 100
    cut = next(n for n in got["notices"] if n["code"] == "results_truncated")
    assert f"1-{len(got['hits'])} of" in cut["message"]
    assert f"offset={len(got['hits'])}" in cut["message"]
    assert got["next_offset"] == len(got["hits"])


def test_search_pages_continue_one_ranking(kb_home, monkeypatch):
    _store(hits=30)
    monkeypatch.setattr(answer_size, "BUDGET", 10_000_000)
    deep = [h["atom_id"] for h in reads.run_kb_search(WORD, k=100)["hits"]]
    assert len(deep) == 31
    monkeypatch.setattr(answer_size, "BUDGET", 12_000)

    seen, offset, pages = [], 0, 0
    while offset is not None:
        page = reads.run_kb_search(WORD, k=25, offset=offset)
        assert answer_size.size(page) <= answer_size.BUDGET
        seen += [h["atom_id"] for h in page["hits"]]
        offset, pages = page.get("next_offset"), pages + 1
    assert seen == deep and pages > 2


def test_a_first_page_that_holds_everything_says_nothing_about_pages(kb_home):
    _store(hits=3)
    got = reads.run_kb_search(WORD, k=8)
    assert "next_offset" not in got
    assert not [n for n in got["notices"] if n["code"] == "results_truncated"]


def test_candidates_past_the_budget_are_cut_and_the_cut_is_said_first():
    out = {"query": "agents",
           "candidates": [{"name": f"Person {i}", "evidence": ["w" * 1_500]} for i in range(60)],
           "probed": 60}
    got = candidates.fitted(out)
    assert answer_size.size(got) <= answer_size.BUDGET
    assert list(got)[0] == "shown"
    assert f"top {len(got['candidates'])} of the 60" in got["shown"]

    small = {"query": "agents", "candidates": [{"name": "One"}]}
    assert candidates.fitted(dict(small)) == small


def test_a_rider_that_would_take_an_answer_past_the_client_limit_is_left_off(monkeypatch):
    monkeypatch.setattr(offers, "note_use", lambda call: None)
    monkeypatch.setattr(rider_rules, "eligible", lambda call, answer: ["readable", "offer"])
    monkeypatch.setitem(riders.PRODUCERS, "readable", lambda call, answer: "r" * 6_000)
    monkeypatch.setitem(riders.PRODUCERS, "offer", lambda call, answer: {"say": "small"})
    answer = {"hits": [{"text": "w" * (answer_size.BUDGET - 100)}]}

    got = riders.attach(Call("search", {"query": "x", "k": 8}), answer)
    assert "readable" not in got and got["offer"] == {"say": "small"}
    assert answer_size.size(got) <= answer_size.CLIENT_MAX
