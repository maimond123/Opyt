"""`answer_size` on plain values: how an answer is measured, and the two ways one is cut to fit
(docs/plans/2026-12-07-answers-fit-the-client.md)."""
from __future__ import annotations

import json

import pytest

from pipeline import answer_size


def test_size_is_the_text_a_client_receives():
    """FastMCP writes an answer as compact JSON with non-ASCII kept (`tests/mcp_session.py` pins
    it), and a client's limit counts that text."""
    answer = {"raw": "naïve “quotes”\nand a line", "n": 3, "none": None}
    assert answer_size.size(answer) == len(json.dumps(answer, separators=(",", ":"),
                                                      ensure_ascii=False))


def test_the_budget_leaves_room_under_the_smallest_client_limit():
    assert answer_size.TEXT_PART < answer_size.BUDGET < answer_size.CLIENT_MAX == 50_000


def test_a_text_that_fits_whole_carries_no_part():
    assert answer_size.text_part("short text", 0) == {}


def _parts(text: str) -> list[dict]:
    parts, offset = [], 0
    while offset is not None:
        parts.append(answer_size.text_part(text, offset))
        offset = parts[-1]["next_offset"]
    return parts


def test_parts_join_back_into_the_whole_text_and_each_says_first_which_part_it_is(monkeypatch):
    monkeypatch.setattr(answer_size, "TEXT_PART", 100)
    text = "".join(f"Paragraph {i} says something about the subject at length.\n\n"
                   for i in range(30))
    parts = _parts(text)
    assert "".join(p["raw"] for p in parts) == text and len(parts) > 3
    for p in parts:
        assert list(p)[:2] == ["part", "body_state"] and p["body_state"] == "partial"
        assert len(p["raw"]) <= 100 and p["raw_chars"] == len(text)
        assert f"of {len(text):,}" in p["part"]
    assert "offset=" in parts[0]["part"] and "last part" in parts[-1]["part"]
    assert parts[-1]["next_offset"] is None


def test_a_part_ends_at_a_paragraph_break_when_one_is_near_the_limit(monkeypatch):
    monkeypatch.setattr(answer_size, "TEXT_PART", 100)
    text = "a" * 85 + "\n\n" + "b" * 200
    assert answer_size.text_part(text, 0)["raw"] == "a" * 85 + "\n\n"
    # A break early in the window is not taken: the part would be needlessly short.
    early = "a" * 10 + "\n\n" + "b" * 200
    assert len(answer_size.text_part(early, 0)["raw"]) == 100


@pytest.mark.parametrize("offset", [-1, 60, 10_000])
def test_an_offset_outside_the_text_says_so(offset):
    got = answer_size.text_part("x" * 60, offset)
    assert set(got) == {"error"} and "next_offset" in got["error"]


def test_shorten_drops_from_the_end_until_the_answer_fits():
    answer = {"hits": [{"i": i, "text": "w" * 1_000} for i in range(10)], "notices": []}
    kept = answer_size.shorten(answer, "hits", budget=4_500)
    assert kept == len(answer["hits"]) == 4 and [h["i"] for h in answer["hits"]] == [0, 1, 2, 3]
    assert answer_size.size(answer) <= 4_500
    answer["hits"].append({"i": 4, "text": "w" * 1_000})
    assert answer_size.size(answer) > 4_500, "the cut keeps every hit that fits"


def test_shorten_leaves_an_answer_that_fits_alone():
    answer = {"hits": [{"i": 1}, {"i": 2}]}
    assert answer_size.shorten(answer, "hits") == 2 and answer == {"hits": [{"i": 1}, {"i": 2}]}
