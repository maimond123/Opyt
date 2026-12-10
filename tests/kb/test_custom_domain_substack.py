"""A Substack on its own domain is one person, not a nameless blog beside them.

The rows are the ones the live store held on 2026-12-06 for the two people MCPtrace's simulated
sessions of 2026-12-05 split (369d2497 Noah Smith, 891070d4 Dwarkesh Patel): the `blog:` row is
bare (no name, no link, no profile) because the article path mints it that way for every site a
linked post is on, and resolve, reading only stored links, left it alone.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from pipeline.curation import maintenance
from pipeline.kb import resolve, schema, substack_hosts
from pipeline.kb.ingest_common import snapshot_hash, store_atom
from pipeline.oracles import admit
from pipeline.oracles.pairs import _one_adapter_per_publication, retire_superseded
from pipeline.oracles import registry
from pipeline.platforms.substack import http as substack_http
from pipeline.platforms.substack import publication
from pipeline.retrieval.filters import candidate_atom_ids
from pipeline.retrieval.who import resolve_who
from pipeline.worker.quota_loop.source import Context

# Captured at import, before the suite pins the probe to "no answer" (tests/conftest.py).
REAL_PROBE = publication.probe_host
NOW = datetime(2026, 12, 6, 12, tzinfo=timezone.utc)


@pytest.fixture()
def conn(kb_home):
    c = schema.connect()
    maintenance.init_schema(c)
    yield c
    c.close()


def _head(conn, eid):
    return schema.current_canonical(conn, eid)


def noah(conn):
    """Session 369d2497's rows, as the store held them."""
    home = ["https://www.noahpinion.blog"]
    schema.upsert_entity(conn, "substack:noahpinion", name="Noah Smith", identity_links=home)
    schema.upsert_entity(conn, "substack:www.noahpinion.blog", name="Noahpinion",
                         identity_links=home, profile={"bio": "Econ blogger",
                                                       "x_handle": "Noahpinion"})
    schema.upsert_entity(conn, "x:user:281877818", name="Noah Smith 🐇🇺🇸🇺🇦🇹🇼",
                         identity_links=home, profile={"handle": "Noahpinion"})
    schema.upsert_entity(conn, "blog:noahpinion.blog")          # bare, as the article path mints it


def citrini(conn):
    """A Substack stored by its subdomain, while its posts sit under its custom domain."""
    schema.upsert_entity(conn, "substack:citrini", name="Citrini",
                         identity_links=["https://citrini.substack.com"])
    schema.upsert_entity(conn, "blog:citriniresearch.com")


def answer(substack: bool, subdomain: str | None = None):
    return lambda host: {"substack": substack, "subdomain": subdomain}


def atom(conn, atom_id, source_type, who_id):
    text = f"{atom_id} on tariffs"
    store_atom(conn, dict(atom_id=atom_id, source_type=source_type, what_kind="opinion",
                          who_id=who_id, when_ts="2026-02-24", when_precision="day",
                          about_entities=[], source_url=f"https://example/{atom_id}",
                          raw_hash=snapshot_hash(text), description=atom_id, payload={},
                          entry_mode="author_referenced"), text)


# ── step 1: the split, reproduced and healed ─────────────────────────────────────

def test_noahs_bare_blog_joins_his_substack_cluster(conn):
    noah(conn)
    resolve.resolve_entities(conn)

    head = _head(conn, "substack:noahpinion")
    assert {r["entity_id"] for r in schema.entities_for_canonical(conn, head)} == {
        "substack:noahpinion", "substack:www.noahpinion.blog", "x:user:281877818",
        "blog:noahpinion.blog"}


def test_dwarkeshs_bare_blog_joins_his_cluster(conn):
    schema.upsert_entity(conn, "x:user:1209960539390201864", name="Dwarkesh Patel",
                         identity_links=["https://www.dwarkesh.com/"],
                         profile={"handle": "dwarkesh_sp"})
    schema.upsert_entity(conn, "substack:www.dwarkesh.com", name="Dwarkesh Podcast",
                         identity_links=["https://www.dwarkesh.com"])
    schema.upsert_entity(conn, "blog:dwarkesh.com")
    resolve.resolve_entities(conn)

    assert _head(conn, "blog:dwarkesh.com") == _head(conn, "x:user:1209960539390201864") \
        == _head(conn, "substack:www.dwarkesh.com")


def test_a_bare_blog_never_joins_the_accounts_that_link_its_host(conn):
    """The store held `blog:bio.xyz` beside two unrelated X accounts whose bios link bio.xyz. A
    bare blog is most often a company or a news site; only a Substack served there joins it."""
    schema.upsert_entity(conn, "x:user:1", identity_links=["https://bio.xyz"])
    schema.upsert_entity(conn, "x:user:2", identity_links=["https://bio.xyz"])
    schema.upsert_entity(conn, "blog:bio.xyz")
    resolve.resolve_entities(conn)

    assert len({_head(conn, e) for e in ("x:user:1", "x:user:2", "blog:bio.xyz")}) == 3


def test_a_who_search_returns_the_posts_filed_under_the_blog(conn):
    noah(conn)
    resolve.resolve_entities(conn)
    atom(conn, "substack:217632453", "substack", "substack:www.noahpinion.blog")
    atom(conn, "blog:noahpinion.blog/p/the-citrini-post-is-just-a-scary", "blog",
         "blog:noahpinion.blog")

    [cluster] = resolve_who(conn, "noahpinion")
    assert candidate_atom_ids(conn, None, None, None, cluster["who_ids"]) == {
        "substack:217632453", "blog:noahpinion.blog/p/the-citrini-post-is-just-a-scary"}


def test_adding_noah_by_his_newsletters_address_lands_on_him(conn):
    """369d2497 got `blog:noahpinion.blog`, `name: null`. Adding goes through `confirm` since
    `add_oracle` was deleted (docs/plans/2026-12-06-one-way-to-add-an-oracle.md)."""
    noah(conn)
    resolve.resolve_entities(conn)                   # maintenance's hourly pass, or any add

    out = admit.confirm(conn, add_handles=["https://www.noahpinion.blog"])

    [added] = out["confirmed"]
    assert added["canonical_id"] == _head(conn, "substack:noahpinion") and added["name"]
    assert _head(conn, "blog:noahpinion.blog") == added["canonical_id"]


# ── step 3: the probe, for a Substack stored by its subdomain ────────────────────

def test_without_an_answer_a_subdomain_keyed_substack_stays_apart(conn):
    citrini(conn)
    resolve.resolve_entities(conn)
    assert _head(conn, "blog:citriniresearch.com") != _head(conn, "substack:citrini")


def test_the_probes_subdomain_joins_the_blog_to_that_publication(conn, monkeypatch):
    citrini(conn)
    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))
    substack_hosts.probe(conn, substack_hosts.unprobed(conn))
    resolve.resolve_entities(conn)
    assert _head(conn, "blog:citriniresearch.com") == _head(conn, "substack:citrini")


def test_a_host_that_is_not_substack_is_stored_and_joins_nothing(conn, monkeypatch):
    citrini(conn)
    monkeypatch.setattr(publication, "probe_host", answer(False))
    assert substack_hosts.probe(conn, substack_hosts.unprobed(conn))["answered"] == 1
    resolve.resolve_entities(conn)

    assert substack_hosts.unprobed(conn) == []
    assert _head(conn, "blog:citriniresearch.com") != _head(conn, "substack:citrini")


def test_a_failed_probe_leaves_the_host_as_it_was_and_asks_again(conn, monkeypatch):
    citrini(conn)
    substack_hosts.probe(conn, substack_hosts.unprobed(conn))      # pinned: no answer
    resolve.resolve_entities(conn)
    assert conn.execute("SELECT COUNT(*) FROM substack_hosts").fetchone()[0] == 0
    assert substack_hosts.unprobed(conn) == ["citriniresearch.com"]
    assert _head(conn, "blog:citriniresearch.com") == "blog:citriniresearch.com"

    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))
    substack_hosts.probe(conn, substack_hosts.unprobed(conn))
    resolve.resolve_entities(conn)
    assert _head(conn, "blog:citriniresearch.com") == _head(conn, "substack:citrini")


def test_a_host_is_asked_once(conn, monkeypatch):
    citrini(conn)
    asked = []
    monkeypatch.setattr(publication, "probe_host",
                        lambda host: asked.append(host) or {"substack": False, "subdomain": None})
    substack_hosts.probe(conn, ["citriniresearch.com"])
    substack_hosts.probe(conn, ["citriniresearch.com"])
    assert asked == ["citriniresearch.com"]


def test_only_a_sites_own_host_is_asked():
    assert substack_hosts.blog_host("blog:noahpinion.blog") == "noahpinion.blog"
    assert substack_hosts.blog_host("blog:unknown") == ""
    assert substack_hosts.blog_host("blog:medium.com/@someone") == ""
    assert substack_hosts.blog_host("substack:www.noahpinion.blog") == ""


def test_adding_by_a_new_custom_domain_lands_on_the_subdomain_keyed_substack(conn, monkeypatch,
                                                                             no_venue):
    schema.upsert_entity(conn, "substack:citrini", name="Citrini",
                         identity_links=["https://citrini.substack.com"])
    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))

    out = admit.confirm(conn, add_handles=["https://www.citriniresearch.com"])

    [added] = out["confirmed"]
    assert added["canonical_id"] == _head(conn, "substack:citrini")
    assert added["name"] == "Citrini"


# ── what one archive request says about a host ───────────────────────────────────

def _archive(pub_id=836125, subdomain="citrini"):
    return {"posts": [{"publication_id": pub_id, "publishedBylines": [{"publicationUsers": [
        {"publication": {"id": 1, "subdomain": "someoneelse"}},
        {"publication": {"id": pub_id, "subdomain": subdomain,
                         "custom_domain": "www.citriniresearch.com"}}]}]}],
        "nextCursor": None}


@pytest.mark.parametrize("status, payload, expected", [
    (200, _archive(), {"substack": True, "subdomain": "citrini"}),
    (200, {"posts": [], "nextCursor": None}, {"substack": True, "subdomain": None}),
    (200, None, {"substack": False, "subdomain": None}),             # an html page
    (200, {"error": "x"}, {"substack": False, "subdomain": None}),
    (404, None, {"substack": False, "subdomain": None}),
    (403, None, None),                                               # Cloudflare's refusal
    (429, None, None),
    (502, None, None),
])
def test_host_answer(status, payload, expected):
    assert publication.host_answer(status, payload) == expected


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


def test_probe_host_asks_the_archive_once_with_its_timeout(monkeypatch):
    calls = []

    def get(url, params, **kw):
        calls.append((url, params, kw))
        return _Resp(200, _archive())
    monkeypatch.setattr(substack_http, "public_get", get)

    assert REAL_PROBE("www.citriniresearch.com") == {"substack": True, "subdomain": "citrini"}
    assert calls == [("https://www.citriniresearch.com/api/v1/archive",
                      {"sort": "new", "limit": 1}, {"timeout": publication.PROBE_TIMEOUT})]


def test_probe_host_reads_no_answer_as_none(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("timed out")
    monkeypatch.setattr(substack_http, "public_get", boom)
    assert REAL_PROBE("slow.example") is None

    monkeypatch.setattr(substack_http, "public_get", lambda *a, **k: _Resp(404, None))
    assert REAL_PROBE("plain.example") == {"substack": False, "subdomain": None}


def _reads(answers: dict):
    """A fake `public_get` answering per host: a `_Resp`, or an exception to raise."""
    asked = []

    def get(url, params, **kw):
        host = url.split("/")[2]
        asked.append(host)
        got = answers[host]
        if isinstance(got, Exception):
            raise got
        return got
    return get, asked


NOT_JSON, SUB = _Resp(404, None), _Resp(200, _archive(35345, "noahpinion"))
GONE, REFUSED = ConnectionError("Could not resolve host"), _Resp(403, None)
YES, NO = {"substack": True, "subdomain": "noahpinion"}, {"substack": False, "subdomain": None}


@pytest.mark.parametrize("bare, www, expected", [
    (NOT_JSON, SUB, YES),           # noahpinion.blog: the bare host only redirects its home page
    (GONE, SUB, YES),               # oneusefulthing.org: the bare host does not exist
    (REFUSED, SUB, YES),
    (NOT_JSON, NOT_JSON, NO),
    (GONE, NOT_JSON, NO),
    (NOT_JSON, GONE, NO),           # en.wikipedia.org: nothing at www., the bare answer stands
    (NOT_JSON, REFUSED, None),      # refused at www.: it may be the Substack, ask again later
    (REFUSED, NOT_JSON, None),      # refused at the bare host: it may be the Substack
    (REFUSED, GONE, None),
    (GONE, GONE, None),
])
def test_a_bare_host_is_asked_again_at_www(monkeypatch, bare, www, expected):
    get, asked = _reads({"noahpinion.blog": bare, "www.noahpinion.blog": www})
    monkeypatch.setattr(substack_http, "public_get", get)
    assert REAL_PROBE("noahpinion.blog") == expected
    assert asked == ["noahpinion.blog", "www.noahpinion.blog"]


def test_a_bare_host_that_is_substack_is_asked_once(monkeypatch):
    get, asked = _reads({"citriniresearch.com": _Resp(200, _archive())})
    monkeypatch.setattr(substack_http, "public_get", get)
    assert REAL_PROBE("citriniresearch.com") == {"substack": True, "subdomain": "citrini"}
    assert asked == ["citriniresearch.com"]


def test_a_probe_inside_a_tool_call_gives_up_at_its_deadline(conn, monkeypatch):
    import threading
    release = threading.Event()
    monkeypatch.setattr(publication, "probe_host",
                        lambda host: release.wait(5) and {"substack": True, "subdomain": "x"})
    citrini(conn)
    try:
        out = substack_hosts.probe(conn, ["citriniresearch.com"], within=0.05)
    finally:
        release.set()
    assert out == {"asked": 1, "answered": 0, "substack": 0}
    assert substack_hosts.unprobed(conn) == ["citriniresearch.com"]


# ── step 4: existing libraries heal in the background ────────────────────────────

def drain(conn, now=NOW):
    """The maintenance jobs that ran, papers left out: it runs on its own inputs and hourly."""
    source, out = maintenance.Maintenance(), []
    while (unit := source.next_unit(conn, now)) is not None:
        out.append(source.record(conn, unit, source.fetch(conn, unit, Context(source.quota))).status)
        assert len(out) < 10, out
    return [job for job in out if job != "papers"]


def test_maintenance_probes_new_blog_hosts_then_resolves(conn, monkeypatch):
    citrini(conn)
    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))

    assert drain(conn) == ["substack", "resolve"]
    assert _head(conn, "blog:citriniresearch.com") == _head(conn, "substack:citrini")
    assert drain(conn, NOW + timedelta(minutes=30)) == []


def test_an_unanswered_host_is_asked_again_when_the_next_blog_arrives_not_hourly(conn,
                                                                                 monkeypatch):
    """Most hosts that do not answer are news sites refusing every bot, every time."""
    citrini(conn)
    assert drain(conn) == ["substack", "resolve"]                  # pinned: no answer
    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))
    assert drain(conn, NOW + timedelta(hours=3)) == ["resolve"]     # the hourly pass: resolve only

    schema.upsert_entity(conn, "blog:example.org")
    assert drain(conn, NOW + timedelta(hours=3, minutes=1)) == ["substack", "resolve"]
    assert _head(conn, "blog:citriniresearch.com") == _head(conn, "substack:citrini")


def test_with_every_host_answered_the_probe_is_never_owed(conn, monkeypatch):
    monkeypatch.setattr(publication, "probe_host", answer(False))
    citrini(conn)
    drain(conn)
    assert drain(conn, NOW + timedelta(hours=5)) == ["resolve"]


# ── one publication is still pulled once ─────────────────────────────────────────

def test_the_merged_custom_domain_and_its_subdomain_substack_are_pulled_once(conn, monkeypatch):
    citrini(conn)
    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))
    substack_hosts.probe(conn, substack_hosts.unprobed(conn))

    pairs = [("substack", "https://citrini.substack.com"),
             ("blog", "https://www.citriniresearch.com")]
    assert _one_adapter_per_publication(conn, pairs, ["blog:citriniresearch.com"]) == [
        ("substack", "https://citrini.substack.com")]


def test_a_subdomain_substack_row_the_blog_won_is_retired(conn, monkeypatch):
    citrini(conn)
    monkeypatch.setattr(publication, "probe_host", answer(True, "citrini"))
    substack_hosts.probe(conn, substack_hosts.unprobed(conn))
    registry.init_state_schema(conn)
    for stype, key in (("substack", "https://citrini.substack.com"),
                       ("blog", "https://www.citriniresearch.com")):
        registry.upsert_source(conn, registry.SourceRow("substack:citrini", stype, key))

    retired = retire_superseded(conn, "substack:citrini",
                                [("blog", "https://www.citriniresearch.com")])

    assert retired == 1
    assert [r["source_type"] for r in conn.execute(
        "SELECT source_type FROM oracle_sources WHERE canonical_id='substack:citrini'")] == ["blog"]
