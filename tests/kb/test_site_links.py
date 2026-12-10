"""The websites where an Oracle writes, read live (pipeline/kb/site_links.py): named beside search
hits, listed and read by `open`, never stored. Network stubbed; no live call."""
from __future__ import annotations

import pytest

from pipeline.kb import schema, site_links
from pipeline.oracles import review_items


@pytest.fixture()
def conn(tmp_path):
    c = schema.connect(tmp_path / "kb.db")
    schema.upsert_entity(c, "x:user:1", name="Christian Catalini")
    review_items.write_found(c, "x:user:1", [
        {"source_type": "blog", "url": "https://www.catalini.com", "kind": review_items.SITE,
         "status": review_items.ADDED, "reasons": ["in their X bio"]},
        {"source_type": "blog", "url": "https://wrap2025.com", "kind": review_items.ALSO,
         "status": review_items.ADDED, "reasons": []}])
    c.commit()
    yield c
    c.close()


def test_a_hits_author_who_writes_at_a_site_is_named_once(conn):
    hits = [{"who_id": "x:user:1", "who_name": "Christian Catalini"},
            {"who_id": "x:user:1", "who_name": "Christian Catalini"},
            {"who_id": "x:user:2", "who_name": "Someone"}]
    assert site_links.writes_at(conn, hits) == [
        {"who_name": "Christian Catalini", "sites": ["https://www.catalini.com"]}]   # no project


def test_only_a_saved_writing_site_and_its_pages_open(conn):
    assert site_links.site_for(conn, "catalini.com") == "https://www.catalini.com"
    assert site_links.site_for(conn, "https://catalini.com/notes/agi-is-here/") == "https://www.catalini.com"
    assert site_links.site_for(conn, "https://wrap2025.com") is None               # a project
    assert site_links.site_for(conn, "https://example.com/post") is None


ENTRIES = [{"url": f"https://catalini.com/notes/n{i}", "lastmod": f"2026-01-{i + 1:02d}"} for i in range(25)] + [
    {"url": "https://catalini.com/writing/how-stablecoins-are-actually-used", "lastmod": "2025-12-19"},
    {"url": "https://catalini.com/research/stablecoins-and-banks", "lastmod": ""}]


def test_a_listing_shows_the_newest_and_the_addresses_with_the_query():
    newest, matching = site_links.pick(ENTRIES, "stablecoins")
    assert len(newest) == site_links.NEWEST and newest[0]["url"].endswith("n24")
    assert [e["url"].rsplit("/", 1)[-1] for e in matching] == [
        "how-stablecoins-are-actually-used", "stablecoins-and-banks"]
    assert site_links.pick(ENTRIES, None)[1] == []


def test_opening_the_site_lists_its_posts_and_stores_nothing(conn, monkeypatch):
    monkeypatch.setattr(site_links.discover, "fetch_sitemap_urls", lambda url: ENTRIES)
    before = conn.execute("SELECT count(*) FROM atoms").fetchone()[0]
    out = site_links.open_link(conn, "catalini.com", "stablecoins")
    assert out["stored"] is False and out["payload"] == {"listed": 27}
    assert "how-stablecoins-are-actually-used" in out["raw"]
    assert conn.execute("SELECT count(*) FROM atoms").fetchone()[0] == before


def test_opening_a_page_reads_its_text(conn, monkeypatch):
    monkeypatch.setattr(site_links.article, "fetch_article", lambda url: {
        "url": url, "final_url": url, "title": "Babysitting The Slop", "date": "2026-03-18",
        "author": "Christian Catalini", "content": "Generating the output is free."})
    out = site_links.open_link(conn, "https://catalini.com/writing/babysitting-the-slop/")
    assert out["raw"] == "# Babysitting The Slop\n\nGenerating the output is free."
    assert out["stored"] is False and out["when_ts"] == "2026-03-18"


def test_a_page_that_could_not_be_read_is_not_found(conn, monkeypatch):
    monkeypatch.setattr(site_links.article, "fetch_article", lambda url: None)
    assert site_links.open_link(conn, "https://catalini.com/writing/gone") is None
