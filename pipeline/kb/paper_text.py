"""
pipeline/kb/paper_text.py — a paper's full text for `open()`: read when the model opens, never kept.

A paper record holds its
abstract and a linked paper only a line, so the KB stays the size of those. When the model opens a
paper, its full text is read then and handed back in that response; it is never written to the
store. The extracted text is cached as a file outside search (`opyt_home()/paper_text/`), so a
second open, or the next part of a long one, downloads nothing, and a paper with no open PDF is not
asked again for a day.

A long full text comes in parts like any opened text (`retrieval/local.py`). A post that links
papers lists them, each with the id `open()` reads it by, and reads none of them itself.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date, timedelta

from opyt_core.paths import opyt_path

from . import ingest_papers, link_cards, link_mint, link_router, owed_links

_RETRY_DAYS = 1          # a paper with no open PDF is asked again after this
_DIR = "paper_text"


def _file(key: str, ext: str):
    return opyt_path(_DIR, hashlib.sha256(key.encode()).hexdigest()[:32] + ext)


def cached(key: str) -> str | None:
    """The full text already read for this paper, or None."""
    try:
        return _file(key, ".txt").read_text()
    except OSError:
        return None


def drop(key: str) -> None:
    """Delete this paper's cached text and its no-PDF stamp, for `forget`. Never raises: a file
    that will not delete leaves a rebuildable cache, never a failed forget."""
    for ext in (".txt", ".none"):
        try:
            _file(key, ext).unlink(missing_ok=True)
        except OSError:
            pass


def _asked_lately(key: str) -> bool:
    try:
        stamp = _file(key, ".none").read_text().strip()
        return date.fromisoformat(stamp) > date.today() - timedelta(days=_RETRY_DAYS)
    except (OSError, ValueError):
        return False


def read(paper: dict, key: str) -> str | None:
    """The paper's full text: the cached file, else read now from its open PDF
    (`ingest_papers.resolve_fulltext`) and cached. None when it has no open PDF, an answer kept for
    `_RETRY_DAYS`. A cache that cannot be written never stops the read."""
    if (text := cached(key)) is not None:
        return text
    if _asked_lately(key):
        return None
    text = ingest_papers.resolve_fulltext(paper)
    try:
        _file(key, ".txt").parent.mkdir(parents=True, exist_ok=True)
        if text:
            _file(key, ".txt").write_text(text)
            _file(key, ".none").unlink(missing_ok=True)
        else:
            _file(key, ".none").write_text(date.today().isoformat())
    except OSError:
        pass
    return text or None


def section(text: str) -> str:
    """The `## Full text` block an open appends."""
    return f"\n\n## Full text\n\n{text}\n"


def _url_of(ref: str) -> str | None:
    """A paper's id (`paper:arXiv:…`, `paper:DOI:…`, `paper:openreview:…`, `paper:url:…`) or URL →
    the URL to look it up by; None for anything else."""
    if ref.startswith(("http://", "https://")):
        return ref if link_router.reference_kind(ref) == "paper" else None
    kind, _, rest = ref.partition(":")
    space, _, ident = rest.partition(":")
    if kind != "paper" or not ident:
        return None
    return {"arXiv": f"https://arxiv.org/abs/{ident}", "DOI": f"https://doi.org/{ident}",
            "openreview": f"https://openreview.net/forum?id={ident}",
            "url": ident if ident.startswith(("http://", "https://")) else f"https://{ident}"}.get(space)


def record_id(conn: sqlite3.Connection, ref: str) -> str | None:
    """The stored record a paper id or URL names under another id (a URL, or an arXiv link to a
    paper keyed on its DOI), or None."""
    url = _url_of(ref)
    aid = link_mint.predicted_atom_id(url, "paper") if url else None
    if aid and aid != ref and conn.execute("SELECT 1 FROM atoms WHERE atom_id=?", (aid,)).fetchone():
        return aid
    return None


def open_unstored(ref: str) -> dict | None:
    """`open()` of a paper with no record, read live by its id or URL: metadata, abstract and full
    text in one response, nothing stored. None when `ref` names no paper we can identify."""
    url = _url_of(ref)
    paper = ingest_papers.paper_from_url(url) if url else None
    if not paper:
        return None
    text = read(paper, ingest_papers.paper_atom_id(paper) or url)
    raw = ingest_papers.paper_to_markdown_full(paper, None)
    if text:
        raw += section(text)
    return {"atom_id": ref, "stored": False, "source_type": "paper", "what_kind": "artifact",
            "source_url": paper.get("url") or url, "description": paper.get("title") or "",
            "body_state": "complete" if text else "partial", "body_basis": "observed",
            "raw": raw, "raw_available": True,
            "payload": {"title": paper.get("title") or "", "year": paper.get("year"),
                        "venue": paper.get("venue") or "",
                        "authors": [a.get("name") for a in paper.get("authors") or []
                                    if isinstance(a, dict) and a.get("name")][:20],
                        "has_fulltext": bool(text)}}


def _record(conn, aid: str):
    return conn.execute("SELECT atom_id, when_ts, when_precision, source_url, payload FROM atoms "
                        "WHERE atom_id=? AND source_type='paper'", (aid,)).fetchone()


def of_record(row: sqlite3.Row) -> str | None:
    """A stored paper record's full text (`read`), rebuilt from its own columns and payload."""
    payload = json.loads(row["payload"] or "{}")
    return read(ingest_papers.paper_from_atom(row, payload), row["atom_id"])


def linked(conn: sqlite3.Connection, atom_id: str, raw: str | None) -> list[dict]:
    """The papers a post links, in order — the paper links in its text, then any record naming the
    post as its referrer — each with its `url`, the `open_id` that `open()` reads it by, and its
    title where the store or a link card has one. No paper is read here: a post's answer stays
    within one client's limit, and each paper's text comes from its own `open`."""
    entries: list[dict] = []
    seen: set[str] = set()
    for url in owed_links.paper_urls(raw or ""):
        aid = link_mint.predicted_atom_id(url, "paper")
        rec = _record(conn, aid) if aid else None
        key = rec["atom_id"] if rec else (aid or url)
        if key not in seen:
            seen.add(key)
            entries.append({"url": url, "open_id": key, "_rec": rec})
    for (aid,) in conn.execute(
            "SELECT atom_id FROM atoms WHERE source_type='paper' AND EXISTS (SELECT 1 FROM "
            "json_each(payload, '$.referenced_by') r WHERE json_extract(r.value, '$.post') = ?)",
            (atom_id,)):
        if aid not in seen:
            seen.add(aid)
            rec = _record(conn, aid)
            entries.append({"url": rec["source_url"], "open_id": aid, "_rec": rec})

    for e in entries:
        rec = e.pop("_rec")
        title = (json.loads(rec["payload"] or "{}").get("title") if rec else None) or (
            (link_cards.stored(conn, e["url"]) or link_cards.Card("", "")).title)
        e["title"] = title or ""
    return entries
