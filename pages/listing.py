"""
pages/listing.py — a library's reader views as a list a host can answer from: "which papers have I
rendered?", "the page about rollups", "what did people comment on?".

Deciding only: a stored page and its comment count in, plain values out. Each source is named the
way the page's own contents list names it (`cards.card`'s `nav`), so a listing and the page it
lists never call a source two different things.
"""
from __future__ import annotations

from pages import cards, store


def sources(page: store.Page) -> list[dict]:
    """Each source on the page, in order: `{kind, title, url}`. `kind` is the library's own
    (`paper`, `x`, `substack`, `blog`, `github`), so a host can pick out the papers."""
    total = len(page.items)
    out = []
    for n, item in enumerate(page.items, 1):
        _, kind, label, _ = cards.card(item, n, total)["nav"]
        out.append({"kind": kind, "title": label, "url": item.get("source_url") or ""})
    return out


def summary(page: store.Page, comments: int, base_url: str) -> dict:
    """One page as the listing shows it. Every source is listed: a page holds at most 50, and
    "which papers have I rendered?" needs all of them. The note, the question the page answered,
    is there when the page has one, so a host can find "the page about rollups"."""
    return {"url": base_url + store.path(page.id), "title": page.title,
            **({"note": page.note} if page.note else {}),
            "made": store.day(page.made).isoformat(), "comments": comments,
            "sources": sources(page)}
