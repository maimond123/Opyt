#!/usr/bin/env python3
"""
scripts/links_not_walks.py — stop pulling the websites discovery found before they became links.

One-time (2026-12-05: a website discovery finds is a link the agent reads on demand, never
pulled). A store discovery ran on before then holds each such site as a source owed refreshes:
its `found_sources` row, its `oracle_sources` pair, its archive walks, and an `added` review row.
Each site is sampled once, as discovery samples a website of theirs (`profile.sample_site`), and
then, in one transaction, its found row, pair and walks go and its review row becomes the link
discovery would now write: `site` when it holds their writing, `also` when it is a project. The
row stays `added`, so the site stays in its Oracle's cluster and its stored items stay theirs.

A site whose sample could not be read is left as it is and reported: a re-run takes it. A site
the user named (an Oracle's root) has no `found_sources` row and is not touched. A found GitHub
account is `forget(source=…)`'s, since its stored repos go with it. Idempotent: a site already
moved has no found row left.

    python scripts/links_not_walks.py --dry-run     # sample and report, no writes
    python scripts/links_not_walks.py               # do it
"""
from __future__ import annotations

import argparse
import sys

# Repo root on the path, so this runs as `python scripts/…` from a clean checkout.
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from pipeline.kb import resolve, schema                            # noqa: E402
from pipeline.kb.writes import write_tx                            # noqa: E402
from pipeline.oracles import found, review_items, roster          # noqa: E402
from pipeline.oracles.discovery import backlink, profile          # noqa: E402
from pipeline.oracles.discovery.verdict import Candidate          # noqa: E402
from pipeline.platforms.url_canon import canonical_identity       # noqa: E402


def due(conn) -> list[found.FoundSource]:
    return [f for f in found.list_found(conn) if f.source_type == "blog"]


def judge(conn, f: found.FoundSource) -> tuple[str | None, tuple]:
    """One found website, sampled as discovery samples one: `(kind, publications it lists)`,
    kind None when it could not be read."""
    head = schema.current_canonical(conn, f.canonical_id)
    oracle = roster.oracle_row(conn, head)
    key = canonical_identity(f.url)
    facts = backlink.facts_for(key, f.url)
    if not facts.reached:
        return None, ()
    sampled = profile.sample_site(Candidate(key, f.url), facts,
                                  resolve.cluster_self_urls(conn, head),
                                  oracle["name"] if oracle else "")
    if sampled.writes is None:
        return None, ()
    return (review_items.SITE if sampled.writes else review_items.ALSO), sampled.listed


def move(conn, f: found.FoundSource, kind: str) -> dict:
    """Stop pulling one found website and save it as a link of `kind`. Returns what went."""
    url = f.url.rstrip("/")
    skey = review_items.source_key(f.url)
    with write_tx(conn, site="links_not_walks"):
        walks = [r[0] for r in conn.execute(
            "SELECT key FROM archive_walks WHERE json_extract(spec,'$.type')=? "
            "AND rtrim(json_extract(spec,'$.url'),'/')=?", (f.source_type, url))]
        for walk in walks:
            conn.execute("DELETE FROM archive_units WHERE walk=?", (walk,))
            conn.execute("DELETE FROM archive_walks WHERE key=?", (walk,))
        pairs = conn.execute("DELETE FROM oracle_sources WHERE source_type=? "
                             "AND rtrim(source_key,'/')=?", (f.source_type, url)).rowcount
        links = conn.execute("UPDATE oracle_review_items SET kind=?, updated_at=datetime('now') "
                             "WHERE source_type=? AND source_key=? AND kind=? AND status=?",
                             (kind, f.source_type, skey, review_items.SOURCE,
                              review_items.ADDED)).rowcount
        if not links:
            review_items.write_found(conn, f.canonical_id, [{
                "source_type": f.source_type, "url": f.url, "kind": kind,
                "status": review_items.ADDED}])
        conn.execute("DELETE FROM found_sources WHERE canonical_id=? AND source_type=? AND url=?",
                     (f.canonical_id, f.source_type, f.url))
    return {"walks": len(walks), "pairs": pairs, "link": kind}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    conn = schema.connect()
    sites, moved, unread = due(conn), 0, []
    for f in sites:
        kind, listed = judge(conn, f)
        also = f"; lists {', '.join(listed)}" if listed else ""
        if kind is None:
            unread.append(f.url)
            print(f"could not read {f.url} ({f.canonical_id}): left as it is")
        elif args.dry_run:
            print(f"would save {f.url} as {kind} ({f.canonical_id}){also}")
        else:
            print(f"saved {f.url} as a link: {move(conn, f, kind)}{also}")
            moved += 1
    print(f"{len(sites)} websites: {moved} moved, {len(unread)} unread")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
