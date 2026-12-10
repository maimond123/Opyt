"""
pages/make.py — make a page of sources on the box. Both ways in call it: the `/v1/pages` route
for an install (its owner token, `pipeline/sharing/page.py`) and the connector's `reader_view` (a
Google account).

Check the items, fetch each paper's PDF beside the page, store the page, hand back its path. A
PDF that cannot be got never fails the page: that paper shows its abstract and its link.
"""
from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor

from pages import pdfs, store

MAX_ITEMS = 50
DEFAULT_TITLE = "Sources"
# What a page draws an item from (`render.py`). Anything else a client sends is dropped, so no
# client can set the PDF a page frames.
_FIELDS = ("atom_id", "source_type", "source_url", "when_ts", "description", "raw")


class Refused(ValueError):
    """Nothing to make a page of. The message says why."""


def create(conn: sqlite3.Connection, owner: str, items: list[dict], title: str | None,
           note: str | None, answer: str | None, now: float, *, fetch_pdfs: bool) -> dict:
    """`{id, path}` of a new page showing `answer` (markdown), then `items` in their order, made
    by `owner`'s library: it is kept until `owner` takes it down. Its papers' PDFs are fetched
    beside it when `fetch_pdfs` (the disk can spare them). Raises `Refused` before anything is
    written."""
    if not items:
        raise Refused("a page needs at least one item")
    if len(items) > MAX_ITEMS:
        raise Refused(f"a page holds at most {MAX_ITEMS} items, and this had {len(items)}")
    kept = [_kept(i) for i in items]
    page_id = store.new_id()
    if fetch_pdfs:
        _fetch_pdfs(page_id, kept)
    store.save(conn, store.Page(page_id, owner, *_words(title, note, answer), kept, now))
    return {"id": page_id, "path": store.path(page_id)}


def name(conn: sqlite3.Connection, owner: str, page_id: str, title: str | None,
         note: str | None, answer: str | None) -> bool:
    """Give a page `owner`'s Mac just made the host's title, note and answer. The web relays
    only `atom_ids` to a Mac, since a Mac on 0.1.0a13 refuses the rest, and names the page here
    once the Mac has made it. False when `owner` has no page by that id."""
    return store.name(conn, owner, page_id, *_words(title, note, answer))


def _words(title: str | None, note: str | None,
           answer: str | None) -> tuple[str, str | None, str | None]:
    """A page's title, note and answer as stored: blank is none, and no title is `DEFAULT_TITLE`."""
    return ((title or "").strip() or DEFAULT_TITLE, (note or "").strip() or None,
            (answer or "").strip() or None)


def _kept(item: dict) -> dict:
    kept = {k: item[k] for k in _FIELDS if isinstance(item.get(k), str)}
    kept["payload"] = item["payload"] if isinstance(item.get("payload"), dict) else {}
    return kept


def _fetch_pdfs(page_id: str, items: list[dict]) -> None:
    """Every paper's PDF fetched beside the page, at the same time. A paper whose PDF arrived
    keeps where it came from, as `pdf_source`."""
    papers = [(n, item) for n, item in enumerate(items, 1) if pdfs.urls(item)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda p: _first_pdf(page_id, *p), papers))
    for (_, item), source in zip(papers, got):
        if source:
            item["pdf_source"] = source


def _first_pdf(page_id: str, n: int, item: dict) -> str | None:
    """The first of the paper's PDF URLs that could be read, now kept as the page's `n`th PDF."""
    return next((u for u in pdfs.urls(item) if pdfs.fetch(u, store.pdf_path(page_id, n))), None)
