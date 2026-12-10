"""The topic filter on a scholar Oracle, and the venue root that rides on the same code.

Two things are being pinned here, and only one of them is the filter itself.

The first is that the selection lives on the `oracle_sources` row rather than on the ingest call.
The web scraper re-pulls a scholar pair forever from `source_key`, so a filter applied only at
ingest time widens back to the whole corpus within one TTL — silently, because nothing reports a
pull that got more than it was asked for. `test_seeding_after_an_ingest_does_not_erase_the_choice`
and `test_the_refresh_pulls_through_the_stored_filter` are that regression.

The second is that an author feed and a venue feed are one code path. `works_filter` reads the
letter OpenAlex prefixes every id with and picks the `/works` field; nothing else branches on it.

Offline throughout: every adapter method that would leave the process is monkeypatched.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from pipeline.platforms import connections
from pipeline.platforms.papers import openalex
from pipeline.kb import schema
from pipeline.oracles import roster
from pipeline.oracles import registry
from pipeline.oracles import pairs
from pipeline.oracles import reference
from pipeline.oracles import identify
from pipeline.oracles import topics
from pipeline.oracles import admit


@pytest.fixture()
def conn(kb_home, tmp_path):
    c = schema.connect(tmp_path / "opyt.db")
    registry.init_state_schema(c)
    yield c
    c.close()


def _scholar_oracle(conn, eid="openalex:A5043841592", name="F. Arnold"):
    schema.upsert_entity(conn, eid, name=name)
    roster.upsert_oracle(conn, eid, name=name)
    conn.commit()
    return eid


# ── one filter builder, two base clauses ────────────────────────────────────────

def test_the_id_prefix_picks_the_base_clause():
    """The whole generalization. An author and a venue differ by one letter, and that letter is
    what makes them the same pull rather than two adapters."""
    assert openalex.works_filter("A5043841592") == "author.id:A5043841592"
    assert openalex.works_filter("S4393918830") == "primary_location.source.id:S4393918830"


def test_topics_and_dates_are_identical_on_both_bases():
    """Neither extra clause knows which base it is attached to — which is why the venue branch
    needed no filter code of its own."""
    for oid in ("A5043841592", "S4393918830"):
        filt = openalex.works_filter(oid, topics="T10404|T11611",
                               since=datetime(2024, 3, 1, tzinfo=timezone.utc))
        assert ",primary_topic.id:T10404|T11611" in filt
        assert ",from_publication_date:2024-03-01" in filt


def test_an_id_with_no_works_field_refuses_rather_than_returning_nothing():
    """`pair_from_member` splits an `openalex:{tail}` entity id and returns the tail unchecked, so
    a malformed entity id reaches here. `author.id:W123` is a well-formed request that returns
    zero works, which reads as "this person published nothing" — the worst lie available."""
    with pytest.raises(ValueError):
        openalex.works_filter("W2741809807")


# ── the stored decision ─────────────────────────────────────────────────────────

def test_a_bad_topic_id_is_dropped_and_the_rest_still_narrow(conn):
    """The list is a host echoing ids back at us. One garbled entry should narrow to the rest
    rather than fail the ingest, and nothing but `T\\d+` reaches a URL."""
    cid = _scholar_oracle(conn)
    registry.upsert_source(conn, registry.SourceRow(cid, "openalex", "A5043841592"))

    stored = registry.set_topic_filter(conn, cid, "A5043841592",
                                 ["T10404", "not-a-topic", "T11611", ""])

    assert stored == "T10404|T11611"


def test_an_empty_list_clears_the_filter_and_omitting_it_leaves_it_alone(conn):
    """Two distinct states with a caller each. `[]` is the only way back to the whole corpus;
    not calling this is what an ordinary top-up does, and a top-up must not unfilter someone."""
    cid = _scholar_oracle(conn)
    registry.upsert_source(conn, registry.SourceRow(cid, "openalex", "A5043841592"))
    registry.set_topic_filter(conn, cid, "A5043841592", ["T10404"])

    assert registry.topic_filter_for(conn, cid, "A5043841592") == "T10404"
    assert registry.set_topic_filter(conn, cid, "A5043841592", []) is None
    assert registry.topic_filter_for(conn, cid, "A5043841592") is None


def test_seeding_after_an_ingest_does_not_erase_the_choice(conn):
    """The regression this feature is most likely to reintroduce. `seed_from_entities` rebuilds
    every pair from `entities`, which carry no topic selection, and it runs after every ingest —
    so an overwriting upsert would erase the user's subjects on their next top-up."""
    cid = _scholar_oracle(conn)
    pairs.seed_from_entities(conn, [cid])
    registry.set_topic_filter(conn, cid, "A5043841592", ["T10404", "T11611"])

    pairs.seed_from_entities(conn, [cid])          # what every later ingest re-runs

    assert registry.topic_filter_for(conn, cid, "A5043841592") == "T10404|T11611"


def test_the_filter_survives_a_recorded_pull(conn):
    """`record_pull` writes the freshness columns on the same row. It must not touch this one."""
    cid = _scholar_oracle(conn)
    pairs.seed_from_entities(conn, [cid])
    registry.set_topic_filter(conn, cid, "A5043841592", ["T10404"])

    registry.record_pull(conn, registry.SourceRow(cid, "openalex", "A5043841592"),
                   last_status="ingested", cursor_ts="2026-09-08T00:00:00+00:00")

    assert registry.topic_filter_for(conn, cid, "A5043841592") == "T10404"


# ── both pulls read the one home ────────────────────────────────────────────────

def test_the_refresh_pulls_through_the_stored_filter(conn, monkeypatch):
    """The non-negotiable half. The web scraper re-pulls a scholar pair forever with nobody
    watching, so it is the one that must not widen: the pair's stored filter reaches the archive
    walk's spec (`archives._begin_pair`)."""
    from pipeline.oracles.sources.web import archives

    seen = {}
    monkeypatch.setattr(archives.archive_run, "begin",
                        lambda conn_, unit, stype, url, **kw: seen.update(kw, url=url)
                        or {"archive_started": True})
    row = registry.SourceRow("openalex:A5043841592", "openalex", "A5043841592",
                       topic_filter="T10404|T11611")

    archives._begin_pair(conn, None, row, None)

    assert seen["topics"] == "T10404|T11611"
    assert seen["url"] == "A5043841592"


# ── the count-first ask ─────────────────────────────────────────────────────────

def test_the_topic_ask_shows_a_bounded_list_and_states_the_rest(conn, monkeypatch):
    """174 subjects is not a list a host can read aloud. The bound is on display only — nothing
    is dropped from the pull by not being named, because everything stays selected."""
    cid = _scholar_oracle(conn)
    monkeypatch.setattr(openalex.OpenAlexClient, "topic_counts",
                        lambda self, oid: [{"id": f"T{i}", "name": f"topic {i}", "count": 200 - i}
                                           for i in range(40)])

    out = topics.scholar_topic_counts(conn, cid)

    assert len(out["topics"]) == topics.TOPIC_SHOW
    assert out["more"] == 40 - topics.TOPIC_SHOW
    assert out["n_topics"] == 40


def test_a_failed_count_returns_no_list(conn, monkeypatch):
    """Fail-safe: a failed count is no list, never an error; the caller says it could not be
    fetched."""
    cid = _scholar_oracle(conn)

    def _boom(self, oid):
        raise RuntimeError("openalex down")

    monkeypatch.setattr(openalex.OpenAlexClient, "topic_counts", _boom)

    assert topics.scholar_topic_counts(conn, cid) is None


# ── the venue root ──────────────────────────────────────────────────────────────

def test_a_venue_resolves_when_exactly_one_source_matches(monkeypatch):
    """`chemrxiv` and `biorxiv` each match one OpenAlex source."""
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name",
                        lambda self, n: [{"id": "https://openalex.org/S4393918830",
                                          "display_name": "ChemRxiv", "works_count": 63600}])

    out = identify.openalex_root("https://chemrxiv.org")

    assert out["openalex_id"] == "S4393918830"
    assert out["name"] == "ChemRxiv"


@pytest.mark.parametrize("hits", [[], [{"id": "https://openalex.org/S1", "display_name": "a"},
                                       {"id": "https://openalex.org/S2", "display_name": "b"}]])
def test_zero_or_several_matches_stay_a_blog(monkeypatch, hits):
    """The uniqueness rule, and the reason it is "exactly one" rather than "take the top hit".
    Of fifteen real blog hosts measured, fourteen match zero sources, while `medium`
    matches 24 (top hit: a medieval studies journal) and `nature` matches 222."""
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name", lambda self, n: hits)

    assert identify.openalex_root("https://simonwillison.net") is None


def test_a_failed_lookup_leaves_the_url_a_blog(monkeypatch):
    """Fail-safe to the plain blog behaviour. A venue OPYT cannot resolve
    is still a readable site; a blog wrongly taken for a venue would pull a stranger's corpus."""
    def _boom(self, n):
        raise RuntimeError("openalex down")

    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name", _boom)

    assert identify.openalex_root("https://chemrxiv.org") is None


def test_a_pasted_openalex_source_url_needs_no_search(monkeypatch):
    """The exact form the ambiguous-venue refusal points at, so a user told to paste one has
    somewhere to paste it."""
    monkeypatch.setattr(openalex.OpenAlexClient, "source",
                        lambda self, sid: {"id": f"https://openalex.org/{sid}",
                                           "display_name": "ChemRxiv", "works_count": 63600})
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name",
                        lambda self, n: pytest.fail("a pasted id must not be name-searched"))

    assert identify.openalex_root("https://openalex.org/S4393918830")["openalex_id"] == "S4393918830"


def test_a_venue_mints_the_same_entity_shape_a_researcher_does(conn, monkeypatch):
    """A venue is a filter on OpenAlex, never a new ingester — so it inherits the scholar pull,
    DOI dedup and the topic filter with no adapter of its own, instead of
    `blog:chemrxiv.org` being scraped as generic articles."""
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name",
                        lambda self, n: [{"id": "https://openalex.org/S4393918830",
                                          "display_name": "ChemRxiv", "works_count": 63600}])

    cid = identify.mint(conn, "https://chemrxiv.org")

    assert cid == "openalex:S4393918830"
    assert pairs.pair_from_member(schema.get_entity(conn, cid)) == ("openalex", "S4393918830")


def test_the_publisher_label_is_searched_not_the_subdomain(monkeypatch):
    """`carol.substack.com` must search "substack", never "carol". Searching the first label puts
    a person's name against a journal index — the wrong question of the wrong corpus, and the one
    way a personal newsletter could resolve to an obscure journal. These
    `substack`, `github` and `wordpress` all match zero OpenAlex sources, so every blog platform
    stays a blog under this rule without anyone maintaining a host list."""
    asked = []
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name",
                        lambda self, n: asked.append(n) or [])

    for url in ("https://chemrxiv.org", "https://carol.substack.com",
                "https://journals.sagepub.com", "https://www.biorxiv.org"):
        identify.openalex_root(url)

    assert asked == ["chemrxiv", "substack", "sagepub", "biorxiv"]


def test_an_open_breaker_skips_the_lookup_entirely(monkeypatch):
    """`available()` before the call, the way frontier's searches do it — a host already known to
    be down must not cost a round trip per pasted URL to rediscover that."""
    monkeypatch.setattr(openalex.OpenAlexClient, "available", lambda self: False)
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name",
                        lambda self, n: pytest.fail("the breaker is open; nothing should be sent"))

    assert identify.openalex_root("https://chemrxiv.org") is None


def test_a_personal_site_is_still_a_blog(conn, monkeypatch):
    """The venue check sits in front of the blog fallthrough, so this is the case that proves it
    only narrows the blog path where it should."""
    monkeypatch.setattr(openalex.OpenAlexClient, "sources_by_name", lambda self, n: [])

    cid = identify.mint(conn, "https://simonwillison.net")

    assert cid.startswith("blog:")


# ── the second door: `confirm(add_handles=…)` ───────────────────────────────────
#
# `add_oracle`'s preview warns about an unfiltered venue with the real count. This is the OTHER
# way the same entity gets minted, and it is the one `onboard`'s `blog` root points a new user at.


def _confirm(conn, monkeypatch, handle):
    """`oracle(action='confirm', add_handles=[handle])`, waking nothing."""
    monkeypatch.setattr("pipeline.worker.job_queue.request_now", lambda *a, **k: True)
    monkeypatch.setattr(connections, "_connected_x", lambda: False)
    return admit.confirm_picks(conn, canonical_ids=None, add_handles=[handle])


def _venue_via_confirm(conn, monkeypatch, host="https://chemrxiv.org",
                       topic_counts=lambda self, oid: []):
    """Confirm a venue through `add_handles`, with the OpenAlex lookups stubbed: the venue, and
    its subject list (`topic_counts`, none by default)."""
    monkeypatch.setattr(openalex.OpenAlexClient, "topic_counts", topic_counts)
    monkeypatch.setattr(identify, "openalex_root",
                        lambda ref: {"openalex_id": "S4393918830", "name": "ChemRxiv",
                                     "works": 63565})
    return _confirm(conn, monkeypatch, host)


def test_confirming_a_venue_by_handle_says_it_is_a_venue(conn, monkeypatch):
    """`confirm` must not return {canonical_id, name, handle, source} for a preprint
    repository and for a personal blog alike, so nothing distinguished a root that pulls in full
    from one where "no filter" means the newest 3%. The user reads a confirmed Oracle either way.
    """
    out = _venue_via_confirm(conn, monkeypatch)

    entry = out["confirmed"][0]
    assert entry["canonical_id"] == "openalex:S4393918830"
    assert entry["needs_topics"] is True
    from pipeline.oracles import asks
    assert asks.ask_for(conn, entry["canonical_id"]).scholar_from is None, (
        "confirmed, with no paper ask until topics are given (ruled, David, 2026-10-04)")


def test_a_person_confirmed_by_handle_is_not_warned(conn, monkeypatch):
    """The warning is about the VENUE default being wrong, not about scholar roots generally. An
    author pull in full is intended (928 works for the most prolific researcher measured)."""
    monkeypatch.setattr(identify, "openalex_root", lambda ref: None)
    monkeypatch.setattr(reference, "scholar_root", lambda ref: ("orcid.org/", "0000-0002-4027-364X"))
    monkeypatch.setattr(identify, "_mint_orcid_entity",
                        lambda c, *a: schema.upsert_entity(c, "openalex:A5043841592",
                                                           name="F. Arnold")
                        or "openalex:A5043841592")

    out = _confirm(conn, monkeypatch, "https://orcid.org/0000-0002-4027-364X")

    assert out["confirmed"][0]["canonical_id"] == "openalex:A5043841592"
    assert "needs_topics" not in out["confirmed"][0]


def test_a_venue_already_narrowed_is_not_warned_again(conn, monkeypatch):
    """The warning asks for a choice. Once the choice exists, repeating it would train the host to
    ignore the one case that matters — and a re-confirm is idempotent, not a new decision."""
    _venue_via_confirm(conn, monkeypatch)
    # `set_topic_filter` writes nothing for a pair that does not exist yet — documented, and the
    # same order `record_pull` requires. A real venue's pair is seeded by its first ingest.
    pairs.seed_from_entities(conn, ["openalex:S4393918830"])
    registry.set_topic_filter(conn, "openalex:S4393918830", "S4393918830", ["T10404"])

    out = _venue_via_confirm(conn, monkeypatch)

    assert "needs_topics" not in out["confirmed"][0]


def test_an_unreadable_registry_still_warns(conn, monkeypatch):
    """Fail-safe direction. Warning twice costs a sentence; staying silent costs 97% of a venue."""
    monkeypatch.setattr(registry, "topic_filter_for",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db locked")))

    out = _venue_via_confirm(conn, monkeypatch)

    assert out["confirmed"][0]["needs_topics"] is True


def test_a_venue_confirmed_by_handle_names_no_pull_cap(conn, monkeypatch):
    """The confirm note must not quote a per-pull cap nothing applies."""
    note = _venue_via_confirm(conn, monkeypatch)["confirmed"][0]["note"]
    assert "2000" not in note and "one pull can hold" not in note


# ── a venue's subjects, chosen from confirm's answer (2026-12-06-one-way-to-add-an-oracle.md) ──

_SUBJECTS = [{"id": "T10404", "name": "Catalysis", "count": 900},
             {"id": "T11611", "name": "Polymers", "count": 400}]


def test_confirming_a_venue_returns_its_subject_list_and_the_next_call(conn, monkeypatch):
    """The venue gets no papers until subjects are chosen, so the list to choose from comes back
    with the confirm, and the note names the ingest that takes the choice."""
    entry = _venue_via_confirm(conn, monkeypatch,
                               topic_counts=lambda self, oid: _SUBJECTS)["confirmed"][0]

    assert [t["id"] for t in entry["scholar_topics"]["topics"]] == ["T10404", "T11611"]
    assert entry["scholar_topics"]["openalex_id"] == "S4393918830"
    assert "oracle(action='ingest', canonical_ids=['openalex:S4393918830'])" in entry["note"]


def test_a_429_from_openalex_still_confirms_the_venue_and_says_so(conn, monkeypatch):
    """OpenAlex refuses with 429 once its daily limit is spent (seen 2026-12-05 and -06). The
    venue is confirmed anyway, and the note says the list could not be fetched and how to ask
    again."""
    def _limit(self, oid):
        raise openalex.SourceError("OpenAlex answered HTTP 429")
    out = _venue_via_confirm(conn, monkeypatch, topic_counts=_limit)
    entry = out["confirmed"][0]

    assert roster.on_roster(conn, "openalex:S4393918830")
    assert "scholar_topics" not in entry
    assert "could not be fetched" in entry["note"] and "without `scholar_topics`" in entry["note"]


def test_ingest_without_subjects_asks_again_and_with_them_pulls_only_those(conn, monkeypatch):
    """`ingest` with no subjects re-asks with the list; with the chosen ids it stores them on the
    venue's pair, where every pull reads them, and records the paper ask the venue was held
    from."""
    from pipeline.oracles import asks
    _venue_via_confirm(conn, monkeypatch, topic_counts=lambda self, oid: _SUBJECTS)
    cid = "openalex:S4393918830"

    again = admit.ask_again(conn, canonical_ids=[cid], force=False, x_lookback=None,
                            web_lookback=None)
    assert [v["canonical_id"] for v in again["needs_topics"]] == [cid]
    assert again["needs_topics"][0]["scholar_topics"]["topics"] == _SUBJECTS

    chosen = admit.ask_again(conn, canonical_ids=[cid], force=False, x_lookback=None,
                             web_lookback=None, scholar_topics=["T10404"])

    assert chosen["needs_topics"] == []
    assert registry.topic_filter_for(conn, cid, "S4393918830") == "T10404"
    assert asks.ask_for(conn, cid).scholar_from is not None
