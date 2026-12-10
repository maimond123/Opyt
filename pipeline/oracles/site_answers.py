"""
pipeline/oracles/site_answers.py — the user's answer to pulling a website discovery found for an
Oracle. Nothing of one is pulled before the user says yes (ruled 2026-12-07).

`progress` asks, once (`progress.other_sources`). The answer comes back through `oracle`:
  • yes — `confirm` with the site's URL (`named`, then `pull`). The site gets what discovery
    gives a Substack it is sure of: a first pull of its whole archive (`found_sources`), through
    the same walk and writing boundary as any site; the posts OPYT stored from it because the
    Oracle linked them become the Oracle's (`coverage.take_over`); and `archives` is owed again.
    Cluster seeding then keeps it current (`review_items.pulled_keys`).
  • no — `oracle(action='decline')` with the Oracles (`admit.decline`, which writes `NO` through
    `decline`): every site still waiting for them stays a link, read on demand, and is not asked
    about again.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from pipeline.kb import schema
from pipeline.kb.writes import write_tx
from pipeline.oracles import coverage
from pipeline.oracles import found
from pipeline.oracles import review_items
from pipeline.oracles import roster
from pipeline.oracles import told
from pipeline.timeparse import utc_iso, utc_now


def shown(url: str) -> str:
    """A site's address as the user is told it: no scheme, no trailing slash."""
    return url.split("://", 1)[-1].rstrip("/")


def named(conn: sqlite3.Connection, reference: str) -> list[dict]:
    """The websites discovery saved for an Oracle (`site` or `also`, not removed) that
    `reference` names: their URL, with or without its scheme, as `progress` shows it. Empty when
    it names none, or on a store without the table."""
    ref = reference.strip()
    key = review_items.source_key(ref if "://" in ref else f"https://{ref}")
    try:
        rows = conn.execute(
            "SELECT * FROM oracle_review_items WHERE source_key=? AND status=? AND kind IN (?, ?) "
            "ORDER BY updated_at, review_id",
            (key, review_items.ADDED, review_items.SITE, review_items.ALSO)).fetchall()
    except sqlite3.OperationalError:
        return []
    return [dict(r) for r in rows if roster.on_roster(conn, r["canonical_id"])]


def pull(conn: sqlite3.Connection, item: dict, *, now: datetime | None = None) -> dict:
    """The user said yes to one website (`named`): record it, and owe its first pull. Returns
    `{canonical_id, name, said}`, the Oracle's head and the line to read back."""
    head = schema.current_canonical(conn, item["canonical_id"])
    name = roster.name_for(conn, head) or head
    out = {"canonical_id": head, "name": name}
    if item.get("answer") == review_items.YES:
        return {**out, "said": f"{name}'s {shown(item['source_url'])} is already being pulled."}
    found.init_schema(conn)                        # DDL commits, so it stays outside the transaction
    told.init_schema(conn)
    reasons = json.loads(item.get("reasons") or "[]")
    with write_tx(conn, site="site_answers.pull"):
        conn.execute("UPDATE oracle_review_items SET answer=? WHERE review_id=?",
                     (review_items.YES, item["review_id"]))
        found.owe_first_pull(conn, found.FoundSource(
            canonical_id=head, source_type=item["source_type"], url=item["source_url"],
            metadata=json.dumps({"metadata": {"reasons": reasons}}),
            found_at=utc_iso(now or utc_now()), pulled_at=None, last_status=None, failures=0,
            retry_at=None, last_error=None))
        coverage.take_over(conn, item["source_type"], item["source_url"])
        told.reopen(conn, head, ["archives"])
    return {**out, "said": f"{name}'s {shown(item['source_url'])} will be pulled, all of it, "
                          f"and kept current."}


def decline(conn: sqlite3.Connection, items: list[dict]) -> None:
    """The user said no to these websites (`review_items.waiting`): each stays a link."""
    with write_tx(conn, site="site_answers.decline"):
        conn.executemany("UPDATE oracle_review_items SET answer=? WHERE review_id=?",
                         [(review_items.NO, it["review_id"]) for it in items])
