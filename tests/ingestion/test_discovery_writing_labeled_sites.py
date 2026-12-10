"""The writing decision against 258 labeled sites (tests/fixtures/writing_sites.json).

Each fixture row is one site's measured sample (`writing.measure`'s numbers, never page text) and
the label a reader gave it from the sampled pages alone: W the person's writing, N not, A mixed.
The sets and their populations are in docs/plans/2026-11-16-source-writing-boundary.md. The floors
are the measured result; a change that lowers one is a regression to look at, not a number to edit.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.oracles.discovery import writing

ROWS = json.loads((Path(__file__).parents[1] / "fixtures" / "writing_sites.json").read_text())
SITE = ("listed", "name", "feed", "typed", "scoped", "links_back")


def _verdict(row):
    return writing.decide(row["site"], row["measures"], **{k: row[k] for k in SITE})


def _kept(label):
    return [r for r in ROWS if r["label"] == label and _verdict(r).keep]


def test_writing_sites_are_named_writing():
    assert len(_kept("W")) >= 84 and sum(r["label"] == "W" for r in ROWS) == 96


def test_non_writing_sites_are_named_projects():
    """3 of 97 are named writing: voicesnap.pro, alliance.xyz and photostructure.com, company
    blogs with real posts."""
    assert len(_kept("N")) <= 3 and sum(r["label"] == "N" for r in ROWS) == 97


@pytest.mark.parametrize("site", ["https://www.nosugarforkids.com", "https://familyhomefinder.com",
                                  "https://deploygraph.com", "https://jevable.com",
                                  "https://www.ycombinator.com/companies/freeport-markets"])
def test_the_pages_discovery_let_in_are_projects(site):
    """The 5,339 product, listing and directory pages forgotten by hand on 2026-11-07."""
    row = next(r for r in ROWS if r["site"] == site)
    assert not _verdict(row).keep


def test_the_untouched_set_holds():
    """Drawn after the rule was frozen and scored once: Hacker News profile links."""
    final = [r for r in ROWS if r["set"] == "final untouched"]
    kept = {lab: sum(r["label"] == lab and _verdict(r).keep for r in final) for lab in "WN"}
    assert kept["W"] >= 22 and kept["N"] <= 1
