"""
pipeline/kb/site_links.py — the websites where an Oracle writes, read live: named beside
search hits (`writes_at`), and opened by `open` (`open_link`). Nothing is stored: a website is a
link, never pulled (2026-12-05).

Only a website discovery saved as where an Oracle writes (`oracle_review_items` kind `site`) is
read, and pages on its host. `open` is not a general web reader. Beside `paper_text`, the other
thing `open` reads live.

| `open(ref)`                                   | answer                                        |
|-----------------------------------------------|-----------------------------------------------|
| the site itself                               | its posts: the newest, and those whose address carries the query's words |
| a page on its host                            | that page's text, read now                    |
| anything else                                 | None (the caller says not found)              |
"""
from __future__ import annotations

import re
import sqlite3
from urllib.parse import urlsplit

from pipeline.kb import schema
from pipeline.oracles import review_items
from pipeline.platforms.url_canon import host_of
from pipeline.platforms.web import article, discover

NEWEST = 20          # posts a listing shows, newest first
MATCHES = 20         # posts a listing shows whose address carries the query's words

_WORD = re.compile(r"[a-z0-9]+")


def _sites(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT canonical_id, source_url FROM oracle_review_items "
                        "WHERE kind=? AND status=?",
                        (review_items.SITE, review_items.ADDED)).fetchall()


def writes_at(conn: sqlite3.Connection, hits: list[dict]) -> list[dict]:
    """Search hits → `[{who_name, sites}]` for each hit's author who writes at a website, in the
    hits' order. Never raises: a store without the table names nothing."""
    try:
        sites = _sites(conn)
    except sqlite3.Error:
        return []
    by_head: dict[str, list[str]] = {}
    for row in sites:
        by_head.setdefault(schema.current_canonical(conn, row["canonical_id"]), []).append(
            row["source_url"])
    out, seen = [], set()
    for h in hits:
        head = schema.current_canonical(conn, h["who_id"]) if h.get("who_id") else None
        if head in by_head and head not in seen:
            seen.add(head)
            out.append({"who_name": h.get("who_name") or "", "sites": sorted(by_head[head])})
    return out


def site_for(conn: sqlite3.Connection, ref: str) -> str | None:
    """The saved website `ref` is, or is a page of; None when it is on none of them."""
    host = host_of(ref if "://" in ref else f"https://{ref}")
    try:
        sites = _sites(conn)
    except sqlite3.Error:
        return None
    return next((r["source_url"] for r in sites if host and host_of(r["source_url"]) == host), None)


def is_home(ref: str, site: str) -> bool:
    """`ref` names the site itself rather than one of its pages. Pure."""
    path = urlsplit(ref if "://" in ref else f"https://{ref}").path.strip("/")
    return path == urlsplit(site).path.strip("/")


def pick(entries: list[dict], query: str | None) -> tuple[list[dict], list[dict]]:
    """A site's listed posts → `(newest, matching)`: the `NEWEST` latest by the date the site
    gives, and up to `MATCHES` others whose address carries every word of the query. Pure."""
    ordered = sorted(entries, key=lambda e: e.get("lastmod") or "", reverse=True)
    newest = ordered[:NEWEST]
    words = set(_WORD.findall((query or "").lower()))
    if not words:
        return newest, []
    shown = {e["url"] for e in newest}
    matching = [e for e in ordered if e["url"] not in shown
                and words <= set(_WORD.findall(urlsplit(e["url"]).path.lower()))]
    return newest, matching[:MATCHES]


def _line(e: dict) -> str:
    date = (e.get("lastmod") or "")[:10]
    return f"- {e['url']}" + (f" ({date})" if date else "")


def open_link(conn: sqlite3.Connection, ref: str, query: str | None = None) -> dict | None:
    """`open` of a saved website or a page on it, read now. None when `ref` is neither, or the
    page could not be read."""
    site = site_for(conn, ref)
    if site is None:
        return None
    if is_home(ref, site):
        scope = urlsplit(site).path.rstrip("/")
        entries = [e for e in discover.fetch_sitemap_urls(site)
                   if not scope or urlsplit(e["url"]).path.startswith(scope)]
        newest, matching = pick(entries, query)
        raw = (f"# {site}\n\n{len(entries)} pages listed. Open one with `open(<its address>)`.\n\n"
               "## Newest\n\n" + "\n".join(_line(e) for e in newest))
        if query:
            raw += (f"\n\n## Addresses with \"{query}\"\n\n"
                    + ("\n".join(_line(e) for e in matching) or "None."))
        return {"atom_id": ref, "stored": False, "source_type": "site", "source_url": site,
                "description": f"The posts {site} lists", "raw": raw, "raw_available": True,
                "body_state": "complete", "body_basis": "observed",
                "payload": {"listed": len(entries)}}
    url = ref if "://" in ref else f"https://{ref}"
    page = article.fetch_article(url)
    if page is None:
        return None
    title = page.get("title") or ""
    return {"atom_id": ref, "stored": False, "source_type": "blog", "source_url": page["final_url"],
            "description": title, "when_ts": page.get("date") or None,
            "raw": (f"# {title}\n\n" if title else "") + page["content"], "raw_available": True,
            "body_state": "complete", "body_basis": "observed",
            "payload": {"author": page.get("author") or "", "site": site}}
