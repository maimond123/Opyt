"""A website discovery found for an Oracle is pulled only after the user says yes (ruled
2026-12-07, docs/plans/2026-12-07-ask-before-pulling-a-site.md): the join that keeps its stored
posts theirs, the question `progress` asks once, the yes through `confirm`, and the no through
`decline`."""
from __future__ import annotations

import pytest

from pipeline.kb import resolve, schema
from pipeline.kb.ingest_common import snapshot_hash, store_atom
from pipeline.oracles import admit, asks, found, milestones, pairs, progress, review_items
from pipeline.oracles import registry, roster
from pipeline.oracles.sources import scraper_tables
from pipeline.oracles import site_answers, windows
from pipeline.platforms import connections
from pipeline.retrieval import reads
from pipeline.worker import liveness

SOREN = "x:user:975243637"
SITE = "https://hypersoren.xyz"


@pytest.fixture()
def conn(kb_home):
    c = schema.connect()
    yield c
    c.close()


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(progress, "PROGRESS_WAIT_SECONDS", 0.0)
    monkeypatch.setattr(connections, "_connected_x", lambda: True)
    monkeypatch.setattr(liveness, "repair_or_report_cached",
                        lambda **kw: {"ok": None, "status": "unknown"})
    monkeypatch.setattr("pipeline.worker.job_queue.request_now", lambda rail, **kw: True)


def _linked_post(conn, host: str, n: int):
    """A post on `host` that an Oracle's X post linked: stored under a bare `blog:{host}`."""
    snap = f"essay {n} on agent memory"
    store_atom(conn, dict(
        atom_id=f"blog:{host}/p{n}", source_type="blog", what_kind="opinion",
        who_id=f"blog:{host}", when_ts="2026-09-09", when_precision="day", about_entities=[],
        source_url=f"https://{host}/p{n}", raw_hash=snapshot_hash(snap),
        description=f"{host} · essay {n}", payload={}, entry_mode="author_referenced"), snap)


def _x(conn, uid: str, handle: str, website: str | None = None, name: str | None = None):
    schema.upsert_entity(conn, uid, name=name or handle, profile={"handle": handle},
                         identity_links=[website] if website else None)


def _sorens_store(conn, *, site_row: bool = True):
    """Soren's shape on David's store: his X website field names his site, the posts of it he
    linked sit under a bare `blog:hypersoren.xyz`, and discovery saved the site as where he
    writes."""
    _x(conn, SOREN, "hypersoren", "http://hypersoren.xyz", "Soren Larson")
    roster.upsert_oracle(conn, SOREN, name="Soren Larson")
    for n in (1, 2):
        _linked_post(conn, "hypersoren.xyz", n)
    if site_row:
        review_items.write_found(conn, SOREN, [{
            "source_type": "blog", "url": SITE, "kind": review_items.SITE,
            "status": review_items.ADDED, "reasons": ["their X website"]}])
    conn.commit()
    resolve.resolve_entities(conn)


def _everything_else_in(conn, cid: str):
    """Asked, discovery done, nothing beyond X owed: `archives` would be done."""
    registry.init_state_schema(conn)
    scraper_tables.init_schema(conn)
    asks.record_ask(conn, cid, x_from=None, web_from=windows.ALL_TIME, scholar_from=None)
    conn.execute("UPDATE oracle_asks SET discovered_at='2026-12-01T00:00:00+00:00'")
    conn.commit()


# ── the join ─────────────────────────────────────────────────────────────────────

def test_a_bare_blog_joins_the_person_whose_x_website_is_its_home(conn):
    _sorens_store(conn, site_row=False)
    assert schema.current_canonical(conn, "blog:hypersoren.xyz") == \
        schema.current_canonical(conn, SOREN)
    hits = reads.run_kb_search("agent memory", who="@hypersoren", k=8)["hits"]
    assert {h["atom_id"] for h in hits} == {"blog:hypersoren.xyz/p1", "blog:hypersoren.xyz/p2"}


def test_a_link_to_a_page_on_a_shared_host_joins_nothing(conn):
    """An author's Amazon book page is not a claim to amazon.com (seen: Taleb's X website)."""
    _x(conn, "x:user:1", "taleb", "https://www.amazon.com/Fat-Tails/dp/B0CD8X5YC5")
    _linked_post(conn, "amazon.com", 1)
    conn.commit()
    resolve.resolve_entities(conn)
    assert schema.current_canonical(conn, "x:user:1") == "x:user:1"


def test_a_home_two_x_accounts_claim_joins_nobody_on_the_claim(conn):
    _x(conn, "x:user:1", "ann", "https://team.example")
    _x(conn, "x:user:2", "bob", "https://team.example")
    _linked_post(conn, "team.example", 1)
    conn.commit()
    resolve.resolve_entities(conn)
    assert schema.current_canonical(conn, "x:user:1") == "x:user:1"
    assert schema.current_canonical(conn, "x:user:2") == "x:user:2"


def test_a_saved_project_site_joins_its_oracle_with_no_x_website(conn):
    """Daniel's shape: no website on his X profile, an `also` row for his site."""
    _x(conn, "x:user:2", "daniel", name="Daniel")
    roster.upsert_oracle(conn, "x:user:2", name="Daniel")
    _linked_post(conn, "danielrupawalla.com", 1)
    review_items.write_found(conn, "x:user:2", [{
        "source_type": "blog", "url": "https://danielrupawalla.com", "kind": review_items.ALSO,
        "status": review_items.ADDED, "reasons": []}])
    conn.commit()
    resolve.resolve_entities(conn)
    assert schema.current_canonical(conn, "blog:danielrupawalla.com") == \
        schema.current_canonical(conn, "x:user:2")


# ── nothing is pulled before a yes ───────────────────────────────────────────────

def _blog_pairs(conn):
    pairs.seed_from_entities(conn)
    return conn.execute("SELECT canonical_id, source_key FROM oracle_sources "
                        "WHERE source_type='blog'").fetchall()


def _owed_first_pulls(conn):
    found.init_schema(conn)
    return conn.execute("SELECT canonical_id, url, pulled_at FROM found_sources").fetchall()


def test_a_found_site_is_not_pulled_before_the_user_says_yes(conn):
    _sorens_store(conn)
    assert _blog_pairs(conn) == [] and _owed_first_pulls(conn) == []


def test_a_yes_pulls_the_site_under_the_person_and_keeps_it_current(conn):
    _sorens_store(conn)
    _everything_else_in(conn, SOREN)
    head = schema.current_canonical(conn, SOREN)
    out = admit.confirm_picks(conn, canonical_ids=None, add_handles=["hypersoren.xyz"])

    entry, = out["confirmed"]
    assert entry["canonical_id"] == head and entry["source"] == "site"
    assert entry["said"] == "Soren Larson's hypersoren.xyz will be pulled, all of it, and kept current."
    assert [r["canonical_id"] for r in roster.list_oracles(conn)] == [SOREN]   # nobody added
    assert [tuple(r) for r in _owed_first_pulls(conn)] == [(head, SITE, None)]
    assert {r["entry_mode"] for r in conn.execute(
        "SELECT entry_mode FROM atoms WHERE who_id='blog:hypersoren.xyz'")} == {"oracle-footprint"}
    assert [tuple(r) for r in _blog_pairs(conn)] == [(head, SITE)]
    # Owed its first pull: `archives` is not done.
    assert milestones.for_picks(conn, [SOREN])[0]["archives"] is False

    again = admit.confirm_picks(conn, canonical_ids=None, add_handles=[SITE])
    assert again["confirmed"][0]["said"] == "Soren Larson's hypersoren.xyz is already being pulled."


def test_a_no_keeps_it_a_link_and_it_is_not_asked_again(conn):
    _sorens_store(conn)
    _everything_else_in(conn, SOREN)
    out = admit.decline(conn, [SOREN])
    assert out["said"] == "hypersoren.xyz stays a link: Opyt won't pull it or ask again."
    assert _blog_pairs(conn) == []
    pick = progress.progress(conn)["picks"][0]
    assert "other_sources" not in pick and "stuck" not in pick
    assert pick["archives"] is True
    from pipeline.kb import site_links
    assert site_links.site_for(conn, "hypersoren.xyz") == SITE      # still a link
    assert admit.decline(conn, [SOREN])["said"] == \
        "Nothing of Soren Larson's was waiting for an answer."


def test_decline_refuses_someone_who_is_not_an_oracle_before_writing(conn):
    _sorens_store(conn)
    out = admit.decline(conn, [SOREN, "x:user:404"])
    assert "x:user:404 is not a confirmed Oracle" in out["error"]
    assert review_items.waiting_by_head(conn)          # Soren's site still waits


# ── progress asks once ───────────────────────────────────────────────────────────

def test_progress_asks_once_and_archives_waits_for_the_answer(conn):
    _sorens_store(conn)
    _everything_else_in(conn, SOREN)

    first = progress.progress(conn)["picks"][0]
    assert first["other_sources"]["message"] == "Soren Larson also writes at hypersoren.xyz. Pull it?"
    assert first["archives"] is False
    assert first["stuck"]["cause"] == "site_question"
    assert "add_handles=['https://hypersoren.xyz']" in first["stuck"]["step"]

    second = progress.progress(conn)["picks"][0]
    assert "other_sources" not in second                       # asked once
    assert second["archives"] is False                         # still unanswered

    asked_at = asks.ask_for(conn, SOREN).asked_at
    out = admit.confirm_picks(conn, canonical_ids=None, add_handles=[SITE])
    # The yes asks nothing new of Soren: a new ask would pull his other web sources again.
    assert asks.ask_for(conn, SOREN).asked_at == asked_at
    assert "coming in" in out["message"] or "asked for" in out["message"]
    third = progress.progress(conn)["picks"][0]
    assert third["archives"] is False and "stuck" not in third  # owed its first pull now


def test_a_site_told_on_the_old_writes_at_line_is_still_asked(conn):
    """David's store said "Writes at: hypersoren.xyz" before the question existed."""
    from pipeline.oracles import told
    _sorens_store(conn)
    _everything_else_in(conn, SOREN)
    rid = conn.execute("SELECT review_id FROM oracle_review_items").fetchone()[0]
    told.init_schema(conn)
    told.mark_found_shown(conn, [(SOREN, rid)])
    assert "Pull it?" in progress.progress(conn)["picks"][0]["other_sources"]["message"]


def test_one_question_names_every_site_of_one_oracle():
    items = [{"review_id": i, "source_url": url, "status": "added", "kind": kind, "reasons": []}
             for i, (url, kind) in enumerate([("https://writing.nikunjk.com", "site"),
                                              ("https://wrap2025.com", "also"),
                                              ("https://plugthatshop.com/", "also")])]
    out = progress.other_sources(items, set(), set(), "Nikunj")
    assert out["message"] == ("Nikunj also writes at writing.nikunjk.com, and has wrap2025.com "
                              "and plugthatshop.com. Pull them?")
    assert progress.other_sources(items, set(), {0, 1, 2}, "Nikunj") is None
