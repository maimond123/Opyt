"""
pipeline/kb/substack_hosts.py — whether Substack serves each `blog:` host Opyt has seen, asked
once per host and kept in `substack_hosts`.

A newsletter Substack serves on its own domain (citriniresearch.com) can be a `blog:{host}` entity
while the person's Substack is keyed on its subdomain (`substack:citrini`, citrini.substack.com).
Nothing stored links the two, so the probe asks the host once, and `resolve` reads the answer
(`subdomains`) to join the blog to that publication. Every writer of a `blog:` entity lands in the
`entities` table, so the hosts owed a probe are read from there (`unprobed`), never from a writer.

`probe` is the one place a host is asked: curation maintenance runs it over every unprobed host,
and adding a person by a site's URL runs it over that one host first. A host that does not answer
gets no row, so it behaves as it did before and is asked again the next time.
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor, wait

from pipeline.kb.writes import write_tx
from pipeline.platforms.substack import publication
from pipeline.platforms.url_canon import canonical_identity
from pipeline.timeparse import utc_iso

# Hosts asked at once. Each is a different site, so this bounds only Opyt's own threads.
_PARALLEL = 8


def blog_host(entity_id: str) -> str:
    """The host a `blog:` entity's id names, or "" when it names none (`blog:unknown`) or names a
    page on a platform rather than a site (`blog:medium.com/@someone`)."""
    if not entity_id.startswith("blog:"):
        return ""
    host = canonical_identity(entity_id.removeprefix("blog:"))
    return host if host and "/" not in host else ""


def _askable(host: str) -> bool:
    """A host whose answer could say something new: a substack.com address already is one."""
    return bool(host) and not (host == "substack.com" or host.endswith(".substack.com"))


def unprobed(conn: sqlite3.Connection) -> list[str]:
    """Every `blog:` entity's host with no stored answer, in order."""
    answered = {r[0] for r in conn.execute("SELECT host FROM substack_hosts")}
    hosts = {blog_host(r[0]) for r in
             conn.execute("SELECT entity_id FROM entities WHERE entity_id LIKE 'blog:%'")}
    return sorted(h for h in hosts if _askable(h) and h not in answered)


def subdomains(conn: sqlite3.Connection) -> dict[str, str]:
    """`{host: "{subdomain}.substack.com"}` for every host Substack serves under a known
    subdomain. A store without the table (a read-only copy that ran no DDL) knows none."""
    try:
        rows = conn.execute("SELECT host, subdomain FROM substack_hosts "
                            "WHERE substack=1 AND subdomain IS NOT NULL").fetchall()
    except sqlite3.OperationalError:
        return {}
    return {host: f"{sub}.substack.com" for host, sub in rows}


def probe(conn: sqlite3.Connection, hosts: list[str], *, within: float | None = None) -> dict:
    """Ask each host not yet answered whether Substack serves it, and store every answer. Returns
    `{asked, answered, substack}` counts. The requests run outside any transaction; the answers
    are written together after.

    `within` bounds the whole call in seconds, for a caller inside a tool call: a host still
    being asked then is left unanswered (its request finishes on its own and is discarded)."""
    answered = {r[0] for r in conn.execute("SELECT host FROM substack_hosts")}
    todo = sorted({h for h in hosts if _askable(h) and h not in answered})
    if not todo:
        return {"asked": 0, "answered": 0, "substack": 0}
    pool = ThreadPoolExecutor(max_workers=min(_PARALLEL, len(todo)))
    asks = {pool.submit(publication.probe_host, h): h for h in todo}
    done, _late = wait(asks, timeout=within)
    pool.shutdown(wait=False, cancel_futures=True)
    got = {asks[f]: f.result() for f in done if f.result() is not None}
    now = utc_iso()
    with write_tx(conn, site="substack_hosts.probe"):
        conn.executemany(
            "INSERT OR REPLACE INTO substack_hosts (host, substack, subdomain, probed_at) "
            "VALUES (?, ?, ?, ?)",
            [(h, int(a["substack"]), a["subdomain"], now) for h, a in got.items()])
    return {"asked": len(todo), "answered": len(got),
            "substack": sum(1 for a in got.values() if a["substack"])}
