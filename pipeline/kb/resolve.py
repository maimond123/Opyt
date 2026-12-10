"""
pipeline/kb/resolve.py — Stage-3 entity resolution (attested links only).

Step-2 mints one entity per platform (e.g. `x:user:{rest_id}`, `substack:{handle}`) for what may
be the same human. Stage-3 links same-person rows into one canonical entity by writing
`canonical_id` (the cluster head; itself when unmerged).

Merge rule: two entities merge iff one's `attests` URL set hits the other's `self` set, or they
share a `self` (union-find). Never merge on shared `attests` alone — that's the squatter defense.
`canonical_id` is fully recomputed from `identity_links` on every run. Two limits on a join from
the links (ruled 2026-12-06, docs/plans/2026-12-06-oracle-follow-ups.md):
  • a contested claim joins nobody: when two or more X accounts claim the same address, none
    joins whoever is that address on the claim alone (`contested`). The account the site itself
    links joins through discovery's record of it, an added source (below);
  • the links never make two confirmed Oracles one: a join whose two sides each hold one is
    refused and recorded (`oracle_lookalikes`), so the user is asked (`oracles/lookalikes.py`).
The other input is the user's own word. Two Oracles they merged (`oracle_merges`) are one on
every run. A source added for an Oracle (`oracle_review_items`, status `added`), or a website of
theirs saved as a link (kind `site` or `also`), joins that Oracle's cluster however the Oracle's
own profile is refreshed, and leaves it again once dismissed (`_join_added`). The entity that
joins is the one that IS the added URL (`own_urls`): a site its home, a scholar its ORCID, an X
account its profile (`x.com/{handle}`, from the stored handle, since its stored links are its
bio's). A GitHub account is none of these, so it never
joins an Oracle (ruled 2026-12-05). A source several Oracles added joins the one that added it
first, and never makes two Oracles one person.

A `blog:{host}` entity is the site at that host even when it stores no link: the article path
mints one bare for every site a saved or linked post is on. So a blog is its host's home page
(`_HOME`, 2026-12-07): an account whose link is that home page joins it, as a source added for an
Oracle does, so the posts an Oracle linked from their own site are theirs. A link to some other
page on the host does not (an Amazon book page, a firm's people page): most bare blogs are news
sites and companies that many unrelated people link a page of. And a blog joins a Substack
publication served at its host (`_join_publications`): a `substack:` entity whose home is the same
host, or the `{subdomain}.substack.com` the probe recorded for it (`substack_hosts.subdomains`).
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from typing import NamedTuple

from pipeline.oracles import pairs
from pipeline.platforms.url_canon import canonical_identity, parse_url

from . import schema
from . import substack_hosts
from .writes import write_tx


# ── URL-set extraction ───────────────────────────────────────────────────────────

# Platforms whose stored `identity_links` is the entity's own home, so the link counts as `self`
# rather than `attests`.
_SELF_PLATFORMS = frozenset({"substack", "blog", "site", "scholar", "openalex"})

# For the scholar platforms only an ORCID counts as `self`: it is unique per person, while an
# institution URL is shared by colleagues and would false-merge them.
_SCHOLAR_PLATFORMS = frozenset({"scholar", "openalex"})
_ORCID_PREFIX = "orcid.org/"

# A site's home page, as its own key. A `blog:{host}` is its home even when it stores no link
# (the article path mints one bare for every site a saved or linked post is on), and only a link
# to that home page names it: a link to a page on a shared host (an Amazon product, a firm's
# people page) is not a claim to the whole site, though `canonical_identity` folds it to the host.
_HOME = "home:"


def _url_sets(entity_id: str, identity_links,
              handle: str | None = None) -> tuple[frozenset, frozenset]:
    """(`self`, `attests`) canonical-URL sets for one entity, per `_SELF_PLATFORMS`. `handle` is
    an X account's stored @handle: its profile is its `self`."""
    platform = (entity_id.split(":", 1)[0] or "").lower()
    canon = frozenset(
        c for c in (canonical_identity(u) for u in (identity_links or [])) if c
    )
    if platform in _SCHOLAR_PLATFORMS:
        selfs = frozenset(c for c in canon if c.startswith(_ORCID_PREFIX))
        return selfs, canon - selfs
    if platform in _SELF_PLATFORMS:
        host = substack_hosts.blog_host(entity_id)
        # a footprint source's stored link is its home; a blog is its host's home page too
        return canon | ({_HOME + host} if host else set()), frozenset()
    attests = canon | _homes(identity_links)
    if platform == "x" and handle:
        return frozenset({canonical_identity(f"https://x.com/{handle}")}), attests
    return frozenset(), attests        # an outbound-storing platform: attests only


def _homes(links) -> frozenset:
    """`_HOME` keys for the links that are a site's home page: no path beyond `/`."""
    out = set()
    for url in links or []:
        parsed = parse_url(url) if isinstance(url, str) else None
        host = canonical_identity(url) if parsed and parsed.path in ("", "/") else ""
        if host and "/" not in host:
            out.add(_HOME + host)
    return frozenset(out)


def own_urls(entity_id: str, identity_links, handle: str | None = None) -> frozenset:
    """The canonical URLs an entity IS, as a source added for an Oracle names it: its `self`
    set, a blog's home as its bare host. A GitHub account has none, so no added source and no
    link joins it to an Oracle."""
    return frozenset(u.removeprefix(_HOME) for u in _url_sets(entity_id, identity_links, handle)[0])


# ── union-find over the self-anchored URL graph ──────────────────────────────────

class _DSU:
    """Disjoint-set with path compression, unioning toward the lexicographically smallest id so
    `find` returns a deterministic, stable representative — the `canonical_id`."""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:              # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            hi, lo = (ra, rb) if ra > rb else (rb, ra)
            self.parent[hi] = lo                   # smaller id wins → stable min-representative


class Lookalike(NamedTuple):
    """Two confirmed Oracles the links would join, held apart: their roster ids (`a` < `b`), the
    address that would join them, and the entity that claims it (None when both are it)."""
    a: str
    b: str
    url: str
    via: str | None


class Resolution(NamedTuple):
    canonical: dict          # {entity_id: canonical_id}
    lookalikes: list         # [Lookalike], those still apart once every join is made


def contested(attest_index: dict) -> frozenset:
    """The addresses two or more X accounts claim: a claim to one of them joins nobody."""
    return frozenset(url for url, who in attest_index.items()
                     if sum(_platform(e) == "x" for e in who) >= 2)


def _components(entities: list, added: dict, subdomains: dict, oracles=frozenset(),
                merges=()) -> Resolution:
    """Every entity's canonical_id over the attested graph, then each blog's Substack
    publication, then the user's merges, then the sources added for Oracles; and the confirmed
    Oracles the links were kept from joining. `entities` is a list of (entity_id,
    identity_links, handle), the stored links only; `added` is `_added_sources`; `subdomains` is
    `substack_hosts.subdomains`; `oracles` the roster's ids; `merges` the user's `(a, b)` pairs.
    canonical_id is the component's min entity_id (its own id when unmerged)."""
    dsu = _DSU()
    self_index: dict[str, set] = defaultdict(set)    # url → entities that are it
    attest_index: dict[str, set] = defaultdict(set)  # url → entities that link to it

    for eid, links, handle in entities:
        dsu.add(eid)                                 # every entity present (singletons too)
        selfs, attests = _url_sets(eid, links, handle)
        for u in selfs:
            self_index[u].add(eid)
        for u in attests:
            attest_index[u].add(eid)

    # Union only along self-URLs, so co-attesters of a third-party link never merge. In a sorted
    # order, so which join a refusal falls on does not change from run to run.
    holds = {eid: frozenset({eid}) for eid in oracles if eid in dsu.parent}
    disputed = contested(attest_index)
    refused: dict[tuple, Lookalike] = {}
    for url in sorted(self_index):
        owners = self_index[url]
        claims = {e for e in attest_index.get(url, ()) if e not in owners}
        if url in disputed:
            claims = {e for e in claims if _platform(e) != "x"}
        group = sorted(owners) + sorted(claims)
        for other in group[1:]:
            pair = _join_linked(dsu, holds, group[0], other)
            if pair and pair not in refused:
                refused[pair] = Lookalike(*pair, url.removeprefix(_HOME),
                                          other if other in claims else None)

    _join_publications(dsu, entities, self_index, subdomains)
    for a, b in merges:
        if a in dsu.parent and b in dsu.parent:
            dsu.union(a, b)
    _join_added(dsu, entities, added)
    canonical = {eid: dsu.find(eid) for eid in dsu.parent}
    return Resolution(canonical, [l for l in refused.values()
                                  if canonical[l.a] != canonical[l.b]])


def _join_linked(dsu: _DSU, holds: dict, a: str, b: str) -> tuple | None:
    """Join `a` and `b` on a link unless each side already holds a confirmed Oracle; `holds`
    maps each component's root to the Oracles in it. Returns the refused pair, one Oracle of
    each side, smaller first."""
    ra, rb = dsu.find(a), dsu.find(b)
    if ra == rb:
        return None
    ha, hb = holds.get(ra, frozenset()), holds.get(rb, frozenset())
    if ha and hb:
        return tuple(sorted((min(ha), min(hb))))
    dsu.union(a, b)
    if ha or hb:
        holds[dsu.find(a)] = ha | hb
    return None


def _join_publications(dsu: _DSU, entities: list, self_index: dict, subdomains: dict) -> None:
    """Each `blog:{host}` joins the `substack:` entities whose home is that host, or the
    subdomain Substack serves it under (`subdomains`, `{host: "x.substack.com"}`)."""
    for eid, _links, _handle in entities:
        host = substack_hosts.blog_host(eid)
        if not host:
            continue
        for home in filter(None, (host, subdomains.get(host))):
            for owner in self_index.get(home, ()):
                if _platform(owner) == "substack":
                    dsu.union(eid, owner)


def _join_added(dsu: _DSU, entities: list, added: dict) -> None:
    """A source added for an Oracle joins it: the cluster of the entity that IS the added URL
    (`own_urls`) joins the Oracle's. Decided once, on the clusters the stored links made, and only
    then joined, so no join can turn a claim into a different one:

    | the cluster an added URL names                   | joins                          |
    |--------------------------------------------------|--------------------------------|
    | named by one Oracle                              | that Oracle                    |
    | named by several Oracles                         | the one whose add is earliest  |
    | is one of the naming Oracles' own cluster        | nothing: it stays theirs       |

    The last row is why one source never makes two Oracles one person. A later adder's claim
    waits: it wins on the resolve after the earlier add is dismissed or its Oracle forgotten."""
    owners: dict[str, set] = defaultdict(set)       # url → entities that are it
    for eid, links, handle in entities:
        for url in own_urls(eid, links, handle):
            owners[url].add(eid)
    claims: dict[str, list] = defaultdict(list)     # cluster → [(add key, Oracle cluster)]
    for oracle, rows in added.items():
        if oracle in dsu.parent:
            for url, key in rows:
                for owner in owners.get(canonical_identity(url), ()):
                    claims[dsu.find(owner)].append((key, dsu.find(oracle)))
    joins = [(cluster, min(by)[1]) for cluster, by in claims.items()
             if cluster not in {oracle for _key, oracle in by}]
    for cluster, oracle in joins:
        dsu.union(cluster, oracle)


# ── stats + orchestration ────────────────────────────────────────────────────────

@dataclass
class ResolveStats:
    """A run's outcome."""

    total_entities: int = 0
    components: int = 0            # distinct canonical_ids (== distinct people/orgs)
    merged_entities: int = 0      # entities that landed in a component of size > 1
    cross_platform: int = 0       # components spanning more than one platform
    merges: list = field(default_factory=list)   # [(canonical_id, [member ids])] size > 1

    def as_dict(self) -> dict:
        return {
            "total_entities": self.total_entities,
            "components": self.components,
            "merged_entities": self.merged_entities,
            "cross_platform": self.cross_platform,
            "duplicate_rows_collapsed": self.total_entities - self.components,
            "merges": self.merges,
        }


def _platform(entity_id: str) -> str:
    return (entity_id.split(":", 1)[0] or "").lower()


def _stats(mapping: dict) -> ResolveStats:
    members: dict[str, list] = defaultdict(list)
    for eid, cid in mapping.items():
        members[cid].append(eid)
    st = ResolveStats(total_entities=len(mapping), components=len(members))
    for cid, ms in members.items():
        if len(ms) > 1:
            st.merged_entities += len(ms)
            st.merges.append((cid, sorted(ms)))
            if len({_platform(m) for m in ms}) > 1:
                st.cross_platform += 1
    st.merges.sort()
    return st


def _handle(profile) -> str | None:
    """The @handle an entity's stored profile carries (every X writer stores one), or None."""
    return json.loads(profile).get("handle") if profile else None


def _loads(links) -> list:
    """`identity_links` is stored as a JSON string; tolerate None/str/already-list."""
    if not links:
        return []
    if isinstance(links, list):
        return links
    try:
        v = json.loads(links)
        return v if isinstance(v, list) else [v]
    except (ValueError, TypeError):
        return []


# ── resolution ─────────────────────────────────────────────────────────────────
def backfill_entities_from_atoms(conn) -> int:
    """Create a minimal `entities` row for any atom author missing one; returns the count."""
    with write_tx(conn, site="resolve.backfill_entities"):
        missing = [r[0] for r in conn.execute(
            "SELECT DISTINCT a.who_id FROM atoms a "
            "LEFT JOIN entities e ON e.entity_id = a.who_id "
            "WHERE a.who_id IS NOT NULL AND e.entity_id IS NULL"
        )]
        for who_id in missing:
            conn.execute("INSERT OR IGNORE INTO entities (entity_id) VALUES (?)", (who_id,))
    if missing:
        from pipeline.ingestion.utils import log
        log(f"[resolve] backfilled {len(missing)} entity row(s) missing for atom authors")
    return len(missing)


def _roster_ids(conn) -> frozenset:
    """Every id an Oracle was confirmed under (`oracles`), which may sit anywhere in its
    cluster."""
    return frozenset(r[0] for r in conn.execute("SELECT canonical_id FROM oracles"))


def _merges(conn) -> list[tuple[str, str]]:
    """The user's merges (`oracle_merges`)."""
    return [(r[0], r[1]) for r in conn.execute("SELECT a, b FROM oracle_merges")]


def _added_sources(conn) -> dict[str, list[tuple[str, tuple]]]:
    """`{entity_id: [(source url, add key)]}` for the sources added to an Oracle: discovery was
    sure of them or the user added them, or a website of theirs is saved as a link
    (`oracle_review_items`, kinds `source`, `site` and `also`). The add key orders adds by when
    each row became `added` (`updated_at`: set on insert, and again when the user adds a pending
    row; `created_at` is when it was found), then by `review_id`. A store without the table adds
    nothing."""
    try:
        rows = conn.execute(
            "SELECT canonical_id, source_url, updated_at, review_id FROM oracle_review_items "
            "WHERE status='added' AND kind IN ('source', 'site', 'also')").fetchall()
    except sqlite3.OperationalError:
        return {}
    out: dict[str, list[tuple[str, tuple]]] = defaultdict(list)
    for cid, url, added_at, review_id in rows:
        out[cid].append((url, (added_at, review_id)))
    return out


def claimed_elsewhere(conn, entity_ids: list[str], head: str) -> set[str]:
    """Of `entity_ids`, those a source added for an Oracle other than `head` names: forgetting
    `head`, or one of its sources, leaves what another Oracle still collects."""
    urls = {canonical_identity(url) for cid, rows in _added_sources(conn).items()
            if schema.current_canonical(conn, cid) != head for url, _key in rows}
    out = set()
    for eid in entity_ids:
        row = schema.get_entity(conn, eid)
        if row and own_urls(eid, _loads(row["identity_links"]), _handle(row["profile"])) & urls:
            out.add(eid)
    return out


def resolve_entities(conn, *, dry_run: bool = False) -> ResolveStats:
    """Recompute every entity's `canonical_id` from the `identity_links` graph and, unless
    `dry_run` (pure read), write it back. Idempotent."""
    if not dry_run:
        backfill_entities_from_atoms(conn)
    rows = schema.all_entities(conn)
    added = _added_sources(conn)
    entities = [(r["entity_id"], _loads(r["identity_links"]), _handle(r["profile"]))
                for r in rows]
    mapping, lookalikes = _components(entities, added, substack_hosts.subdomains(conn),
                                      _roster_ids(conn), _merges(conn))
    if not dry_run and mapping:
        # A head that moves leaves `oracles` rows on the id each was confirmed under: every
        # roster read folds them (`schema.ROSTER_HEADS_SQL`, `oracles/roster.py`).
        schema.set_canonical_ids(conn, mapping)
        with write_tx(conn, site="resolve.lookalikes"):
            conn.execute("DELETE FROM oracle_lookalikes")
            conn.executemany("INSERT INTO oracle_lookalikes (a, b, url, via) VALUES (?, ?, ?, ?)",
                             lookalikes)
        # `oracle_sources` rows are keyed by head and read by head, so they move with it here,
        # in the one place a head changes.
        pairs.adopt_orphaned_sources(conn)
    return _stats(mapping)


def cluster_self_urls(conn, canonical_id: str) -> frozenset:
    """The canonical URLs one cluster's members ARE (`own_urls`: a site's home, a scholar's ORCID,
    an X account's profile). Discovery treats them as already known."""
    return frozenset().union(*(
        own_urls(r["entity_id"], _loads(r["identity_links"]), _handle(r["profile"]))
        for r in schema.entities_for_canonical(conn, canonical_id)))
