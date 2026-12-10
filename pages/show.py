"""
pages/show.py — a page as its reader gets it from the box: drawn from its stored
items on every request, so a design change reaches pages already made. An unknown or taken-down link gets
nothing here; the route answers it with `render.gone`.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from pages import render, store


# How each is served. A page's link is its only secret: no search
# engine, no cache, no referrer carries it on.
PAGE_HEADERS = {"Content-Security-Policy": render.CSP, "X-Robots-Tag": "noindex, nofollow",
                "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff"}
PDF_HEADERS = {"X-Robots-Tag": "noindex, nofollow", "Referrer-Policy": "no-referrer",
               "Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff"}
ASSET_HEADERS = {"Cache-Control": "public, max-age=3600", "X-Content-Type-Options": "nosniff"}
COMMENT_HEADERS = {"X-Robots-Tag": "noindex, nofollow", "Referrer-Policy": "no-referrer",
                   "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


# What a page with a paper's PDF loads from its own address (`/p/assets/<name>`): the script that
# draws the PDF into its card, and PDF.js, which it draws with.
_HERE = Path(__file__).parent
ASSETS = {"paper.mjs": _HERE / "paper.mjs",
          "pdf.min.mjs": _HERE / "pdfjs" / "pdf.min.mjs",
          "pdf.worker.min.mjs": _HERE / "pdfjs" / "pdf.worker.min.mjs"}


def page(conn: sqlite3.Connection, page_id: str) -> str | None:
    """The page's HTML, or None when no page has this id."""
    got = store.read(conn, page_id)
    if got is None:
        return None
    items = [_framed(page_id, n, item) for n, item in enumerate(got.items, 1)]
    return render.page(items, title=got.title, note=got.note, answer=got.answer,
                       made=store.day(got.made))


def pdf(conn: sqlite3.Connection, page_id: str, n: int) -> Path | None:
    """The file of a page's `n`th PDF, or None."""
    if store.read(conn, page_id) is None:
        return None
    path = store.pdf_path(page_id, n)
    return path if path.is_file() else None


def _framed(page_id: str, n: int, item: dict) -> dict:
    """The item, with the copy of its PDF to frame (`pdf_url`) while the page keeps one. A PDF
    that is not there leaves the paper's abstract and link."""
    if item.get("pdf_source") and store.pdf_path(page_id, n).is_file():
        return {**item, "pdf_url": f"{store.path(page_id)}/pdf/{n}"}
    return item
