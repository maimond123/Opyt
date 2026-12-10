"""
pages/store.py — pages of sources: their rows, their comments, and their PDFs on disk.

The one writer of the `pages` and `page_comments` tables in the box's `service.db`
(`service/db.py`, which runs `DDL`) and of `pages/<id>/`, where a page's papers keep their PDFs.
Every function takes the caller's connection. Every write is one `write_tx`
(`pipeline/kb/writes.py`): it waits out the box's other writers, and it joins a caller's own
`write_tx` instead of committing it early.

A page's comments are deleted wherever the page is (`_drop`). A page is kept until whoever made
it takes it down (`delete`) or deletes their library (`delete_all`); nothing expires.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import NamedTuple

from opyt_core.paths import opyt_path
from pipeline.kb.writes import write_tx

_DIR = "pages"
_ID = re.compile(r"^[A-Za-z0-9_-]{22}$")
# A folder this young may belong to a page still being made, whose row has not landed yet.
_MAKING = 3600

DDL = """
-- A PAGE OF SOURCES, readable by anyone holding its link until its owner takes it down
-- (`pages/store.py`). The id is the link's only secret. `items` is what the page is drawn from,
-- per request, so a design change reaches pages already made; a paper's fetched PDF sits beside
-- it on disk (`pages/<id>/`).
CREATE TABLE IF NOT EXISTS pages (
  id      TEXT PRIMARY KEY,   -- 128 random bits
  owner   TEXT NOT NULL,      -- the library that made it; only its owner token deletes it
  title   TEXT NOT NULL,
  note    TEXT,
  answer  TEXT,               -- markdown: the host's answer, drawn above the sources
  items   TEXT NOT NULL,      -- JSON list, one object per source, as `pages/render.py` takes it
  made    REAL NOT NULL,      -- unix seconds
  expires REAL NOT NULL       -- unused, holds `made`: pages once expired, and a box made then has it
);

-- A COMMENT on a page of sources, written by anyone holding the page's link, and deleted with its
-- page. The comment that starts a thread says where it is attached: `item`, and for a passage its
-- `quote` with the text around it, which is how the page finds the passage again. A reply names
-- its `thread`. Only `key_sha256`'s key, which the poster's browser holds, deletes it sooner.
CREATE TABLE IF NOT EXISTS page_comments (
  id         TEXT PRIMARY KEY,   -- random
  page_id    TEXT NOT NULL,
  thread     TEXT NOT NULL,      -- the id of the comment that started the thread: its own, for that one
  item       INTEGER,            -- which source on the page, counted from 1 (0 is the answer); NULL on a reply
  quote      TEXT,               -- the passage commented on; NULL for a whole source, and on a reply
  prefix     TEXT,               -- the source's text just before the passage
  suffix     TEXT,               -- and just after it
  name       TEXT NOT NULL,      -- as the commenter typed it
  body       TEXT NOT NULL,
  made       REAL NOT NULL,      -- unix seconds
  key_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_page_comments_page ON page_comments(page_id, made);
"""


class Page(NamedTuple):
    id: str
    owner: str
    title: str
    note: str | None
    answer: str | None    # markdown: the host's answer, drawn above the sources
    items: list[dict]
    made: float


class Comment(NamedTuple):
    id: str
    thread: str           # the id of the comment that started its thread: its own, for that one
    item: int | None      # which source it is on, counted from 1 (0 is the answer); None on a reply
    quote: str | None     # the passage; None for a whole source, and on a reply
    prefix: str | None    # the source's text just before the passage, and just after it: how
    suffix: str | None    # the page finds the passage again
    name: str
    body: str
    made: float


def new_id() -> str:
    """128 random bits, the link's only secret."""
    return secrets.token_urlsafe(16)


def valid_id(page_id: str) -> bool:
    """Whether `page_id` could be one `new_id` made. Checked before it names a row or a folder."""
    return bool(_ID.match(page_id or ""))


def day(ts: float) -> date:
    """The UTC day of a stored time."""
    return datetime.fromtimestamp(ts, timezone.utc).date()


def path(page_id: str) -> str:
    """Where a page is read, under its server's own address; its PDFs are read under it."""
    return f"/p/{page_id}"


def pdf_path(page_id: str, n: int) -> Path:
    """Where the PDF of a page's `n`th source is kept."""
    return opyt_path(_DIR, page_id, f"{n}.pdf")


def save(conn: sqlite3.Connection, page: Page) -> None:
    """Store a new page. Its PDFs are already in its folder. `expires` is a column from when pages
    expired; it is NOT NULL on a box made then, so it holds `made` and nothing reads it."""
    with write_tx(conn, site="pages.save"):
        conn.execute("INSERT INTO pages (id, owner, title, note, answer, items, made, expires) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (page.id, page.owner, page.title, page.note, page.answer,
                      json.dumps(page.items), page.made, page.made))


def read(conn: sqlite3.Connection, page_id: str) -> Page | None:
    """The page, or None when there is none."""
    if not valid_id(page_id):
        return None
    row = conn.execute("SELECT id, owner, title, note, answer, items, made FROM pages "
                       "WHERE id = ?", (page_id,)).fetchone()
    if row is None:
        return None
    return Page(row[0], row[1], row[2], row[3], row[4], json.loads(row[5]), row[6])


def owned(conn: sqlite3.Connection, owner: str) -> list[tuple[Page, int]]:
    """Every page `owner` made, newest first, each with how many comments it has."""
    rows = conn.execute(
        "SELECT p.id, p.owner, p.title, p.note, p.answer, p.items, p.made, "
        "(SELECT count(*) FROM page_comments c WHERE c.page_id = p.id) "
        "FROM pages p WHERE p.owner = ? ORDER BY p.made DESC, p.rowid DESC", (owner,)).fetchall()
    return [(Page(r[0], r[1], r[2], r[3], r[4], json.loads(r[5]), r[6]), r[7]) for r in rows]


def export(conn: sqlite3.Connection, owner: str) -> list[dict]:
    """Every page `owner` made with every comment on it, as plain values: what the owner's Mac
    keeps as its copy (`pipeline/sharing/page_snapshot.py`)."""
    return [{**page._asdict(), "comments": [c._asdict() for c in comments(conn, page.id)]}
            for page, _ in owned(conn, owner)]


def name(conn: sqlite3.Connection, owner: str, page_id: str, title: str, note: str | None,
         answer: str | None) -> bool:
    """Set the title, note and answer of one of `owner`'s pages. False when `owner` has no page by
    that id. Only for a page just made on the owner's Mac for a web call (`make.name`)."""
    if not valid_id(page_id):
        return False
    with write_tx(conn, site="pages.name"):
        return conn.execute("UPDATE pages SET title = ?, note = ?, answer = ? "
                            "WHERE id = ? AND owner = ?",
                            (title, note, answer, page_id, owner)).rowcount == 1


def delete(conn: sqlite3.Connection, owner: str, page_id: str) -> bool:
    """Take one of `owner`'s pages down now. False when `owner` has no page by that id."""
    if not valid_id(page_id):
        return False
    with write_tx(conn, site="pages.delete"):
        gone = _drop(conn, "id = ? AND owner = ?", (page_id, owner))
    if gone:
        _remove_folder(page_id)
    return bool(gone)


def delete_all(conn: sqlite3.Connection, owner: str) -> int:
    """Take every page `owner` made down now, with its comments and its folder: part of deleting
    the library (`service/deletion.py`). Returns how many pages. A folder that outlives its row is
    the purge's to clear."""
    with write_tx(conn, site="pages.delete_all"):
        ids = [r[0] for r in conn.execute("SELECT id FROM pages WHERE owner = ?", (owner,))]
        _drop(conn, "owner = ?", (owner,))
    for page_id in ids:
        _remove_folder(page_id)
    return len(ids)


def purge(conn: sqlite3.Connection, now: float) -> int:
    """Delete every folder no page names and older than `_MAKING` (a making or a deletion that
    died midway). Returns how many."""
    live = {r[0] for r in conn.execute("SELECT id FROM pages")}
    root = opyt_path(_DIR)
    swept = 0
    for folder in root.iterdir() if root.is_dir() else ():
        if folder.name not in live and folder.stat().st_mtime < now - _MAKING:
            shutil.rmtree(folder, ignore_errors=True)
            swept += 1
    return swept


def _drop(conn: sqlite3.Connection, where: str, params: tuple) -> int:
    """Delete the pages `where` matches, and their comments with them. Returns how many pages.
    Every deletion of a page goes through here."""
    conn.execute(f"DELETE FROM page_comments WHERE page_id IN (SELECT id FROM pages WHERE {where})",
                 params)
    return conn.execute(f"DELETE FROM pages WHERE {where}", params).rowcount


def _remove_folder(page_id: str) -> None:
    shutil.rmtree(opyt_path(_DIR, page_id), ignore_errors=True)


# ── a page's comments ─────────────────────────────────────────────────────────────

_COMMENT = "id, thread, item, quote, prefix, suffix, name, body, made"


def comments(conn: sqlite3.Connection, page_id: str) -> list[Comment]:
    """Every comment on the page, oldest first."""
    rows = conn.execute(f"SELECT {_COMMENT} FROM page_comments WHERE page_id = ? "
                        f"ORDER BY made, rowid", (page_id,)).fetchall()
    return [Comment(*row) for row in rows]


def add_comment(conn: sqlite3.Connection, page_id: str, comment: Comment,
                key_sha256: str) -> None:
    """Keep a new comment, with the hash of the key that can delete it."""
    with write_tx(conn, site="pages.add_comment"):
        conn.execute(f"INSERT INTO page_comments (page_id, key_sha256, {_COMMENT}) "
                     f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (page_id, key_sha256, *comment))


def comment_key(conn: sqlite3.Connection, page_id: str, comment_id: str) -> str | None:
    """The hash of the key that deletes this comment, or None when the page has no such comment."""
    row = conn.execute("SELECT key_sha256 FROM page_comments WHERE page_id = ? AND id = ?",
                       (page_id, comment_id)).fetchone()
    return row[0] if row else None


def delete_comment(conn: sqlite3.Connection, page_id: str, comment_id: str) -> None:
    """Delete one comment, and the replies to it when it started a thread."""
    with write_tx(conn, site="pages.delete_comment"):
        conn.execute("DELETE FROM page_comments WHERE page_id = ? AND (id = ? OR thread = ?)",
                     (page_id, comment_id, comment_id))
