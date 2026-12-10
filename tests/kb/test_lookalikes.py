"""Claims, confirmed Oracles and the user's merges in resolve (ruled 2026-12-06,
docs/plans/2026-12-06-oracle-follow-ups.md).

The six scenarios David approved, on `resolve._components` with plain values: a website claimed by
two or more X accounts joins none of them on the claim (option 1), the links never make two
confirmed Oracles one (option 2), and the user's merge is honoured on every resolve. Then the run
that wraps it: the note, said once, `merge`, and a confirm that cross-links an Oracle.
"""
from __future__ import annotations

import pytest

from pipeline.kb import resolve, schema
from pipeline.oracles import admit, identify, lookalikes, roster


def x(n: str, *links: str, handle: str | None = None):
    return (f"x:user:{n}", list(links), handle or n)


def site(host: str):
    return (f"blog:{host}", [f"https://{host}"], None)


def heads(entities, added=None, oracles=(), merges=()):
    out = resolve._components(entities, added or {}, {}, frozenset(oracles), merges)
    return out.canonical, out.lookalikes


def together(canonical, a, b) -> bool:
    return canonical[a] == canonical[b]


def added_by_site(oracle: str, *urls: str) -> dict:
    """What discovery records of a site's own links: sources added for its Oracle."""
    return {oracle: [(u, ("2026-12-06", i)) for i, u in enumerate(urls)]}


# ── the six scenarios ──────────────────────────────────────────────────────────────

A16Z = [site("a16z.com"), x("a16z", "https://a16z.com"), x("partner1", "https://a16z.com"),
        x("partner2", "https://a16z.com")]


def test_1_a_site_claimed_by_several_accounts_joins_only_the_one_it_links():
    canonical, _ = heads(A16Z, oracles={"blog:a16z.com"})
    assert len(set(canonical.values())) == 4                         # nobody joins on the claim
    canonical, _ = heads(A16Z, added_by_site("blog:a16z.com", "https://x.com/a16z"),
                         oracles={"blog:a16z.com"})
    assert together(canonical, "blog:a16z.com", "x:user:a16z")
    assert not together(canonical, "blog:a16z.com", "x:user:partner1")
    assert not together(canonical, "blog:a16z.com", "x:user:partner2")


def test_2_a_claim_only_one_account_makes_joins_as_before():
    canonical, apart = heads([site("noahpinion.blog"), x("noah", "https://noahpinion.blog")])
    assert together(canonical, "blog:noahpinion.blog", "x:user:noah") and apart == []


PERIODIC = [site("periodic.com"), x("liam", "https://periodic.com"),
            x("periodiclabs", "https://periodic.com")]


def test_3_a_contested_site_is_alone_until_it_links_its_own_account():
    canonical, _ = heads(PERIODIC, oracles={"blog:periodic.com"})
    assert len(set(canonical.values())) == 3                         # the site alone
    canonical, _ = heads(PERIODIC, added_by_site("blog:periodic.com",
                                                 "https://x.com/periodiclabs"),
                         oracles={"blog:periodic.com"})
    assert together(canonical, "blog:periodic.com", "x:user:periodiclabs")
    assert not together(canonical, "blog:periodic.com", "x:user:liam")


def test_4_links_never_make_two_confirmed_oracles_one():
    entities = [site("periodic.com"), x("liam", "https://periodic.com")]
    canonical, apart = heads(entities)
    assert together(canonical, "blog:periodic.com", "x:user:liam")   # today's join, one Oracle
    canonical, apart = heads(entities, oracles={"blog:periodic.com", "x:user:liam"})
    assert not together(canonical, "blog:periodic.com", "x:user:liam")
    assert apart == [resolve.Lookalike("blog:periodic.com", "x:user:liam", "periodic.com",
                                       "x:user:liam")]


NOAH = [site("noahpinion.blog"), x("noah", "https://noahpinion.blog", handle="Noahpinion")]


def test_5_one_person_confirmed_twice_stays_two_until_the_user_merges_them():
    both = {"blog:noahpinion.blog", "x:user:noah"}
    canonical, apart = heads(NOAH, oracles=both)
    assert not together(canonical, "blog:noahpinion.blog", "x:user:noah")
    assert [(l.a, l.b) for l in apart] == [("blog:noahpinion.blog", "x:user:noah")]
    canonical, apart = heads(NOAH, oracles=both,
                             merges=[("blog:noahpinion.blog", "x:user:noah")])
    assert together(canonical, "blog:noahpinion.blog", "x:user:noah") and apart == []


def test_6_an_address_nobody_is_joins_nobody_however_many_claim_it():
    entities = [x(f"user{i}", "https://linktr.ee") for i in range(13)]
    for oracles in ((), {"x:user:user0", "x:user:user1"}):
        canonical, apart = heads(entities, oracles=oracles)
        assert len(set(canonical.values())) == 13 and apart == []


# ── the pieces the scenarios rest on ───────────────────────────────────────────────

def test_a_contested_address_counts_only_x_accounts():
    index = {"a.com": {"x:user:1", "x:user:2"}, "b.com": {"x:user:1", "github:b"},
             "c.com": {"x:user:3"}}
    assert resolve.contested(index) == frozenset({"a.com"})


def test_an_oracle_and_someone_not_confirmed_still_join_on_a_link():
    """Option 2 holds apart two Oracles only: a pick joins the person from curation it links."""
    canonical, apart = heads(NOAH, oracles={"x:user:noah"})
    assert together(canonical, "blog:noahpinion.blog", "x:user:noah") and apart == []


# ── the run around it: the store, the note, merge, confirm ───────────────────────────

@pytest.fixture()
def conn(kb_home, tmp_path):
    c = schema.connect(tmp_path / "opyt.db")
    yield c
    c.close()


def _store_noah(conn):
    schema.upsert_entity(conn, "blog:noahpinion.blog", name="Noahpinion",
                         identity_links=["https://noahpinion.blog"])
    schema.upsert_entity(conn, "x:user:noah", name="Noah Smith",
                         identity_links=["https://noahpinion.blog"],
                         profile={"handle": "Noahpinion"})
    roster.upsert_oracle(conn, "blog:noahpinion.blog", name="Noahpinion")
    roster.upsert_oracle(conn, "x:user:noah", name="Noah Smith")
    resolve.resolve_entities(conn)


def test_the_note_is_said_once_and_names_what_links_them(conn):
    _store_noah(conn)
    first = lookalikes.tell(conn)
    assert [a["canonical_ids"] for a in first] == [["blog:noahpinion.blog", "x:user:noah"]]
    assert first[0]["because"] == "Noah Smith's X links noahpinion.blog"
    assert "Merge them" not in first[0]["note"] and "oracle(action='merge'" in first[0]["note"]
    assert lookalikes.tell(conn) == []                    # a no needs nothing: not asked again


def test_a_merge_is_the_users_word_and_outlives_every_resolve(conn):
    _store_noah(conn)
    out = admit.merge(conn, ["x:user:noah", "blog:noahpinion.blog"])
    assert out["merged"] == "blog:noahpinion.blog"
    assert out["said"] == "Noah Smith and Noahpinion are now one Oracle, Noah Smith."
    for _ in range(2):
        resolve.resolve_entities(conn)
        assert schema.current_canonical(conn, "x:user:noah") == "blog:noahpinion.blog"
    assert conn.execute("SELECT count(*) FROM oracle_lookalikes").fetchone()[0] == 0
    assert len(roster.confirmed_oracles(conn)) == 1


@pytest.mark.parametrize("ids, refusal", [
    (["x:user:noah"], "exactly two"),
    (["x:user:noah", "x:user:noah"], "exactly two"),
    (["x:user:noah", "x:user:nobody"], "x:user:nobody is not a confirmed Oracle"),
])
def test_a_merge_refuses_before_it_writes(conn, ids, refusal):
    _store_noah(conn)
    out = admit.merge(conn, ids)
    assert refusal in out["error"] and "Nothing was written" in out["error"]
    assert conn.execute("SELECT count(*) FROM oracle_merges").fetchone()[0] == 0


def test_adding_someone_whose_links_tie_them_to_an_oracle_keeps_both_and_asks(conn, monkeypatch):
    """Scenario 4 through confirm: Periodic Labs is an Oracle, and adding Liam, whose X claims
    periodic.com, no longer answers that Periodic Labs was already one of your Oracles."""
    schema.upsert_entity(conn, "blog:periodic.com", name="Periodic Labs",
                         identity_links=["https://periodic.com"])
    roster.upsert_oracle(conn, "blog:periodic.com", name="Periodic Labs")
    monkeypatch.setattr(identify, "fetch_x_identity", lambda h: {
        "user_id": "liam", "handle": "LiamFedus", "display_name": "Liam Fedus",
        "site": "https://periodic.com"})
    out = admit.confirm_picks(conn, canonical_ids=None, add_handles=["@LiamFedus"])
    assert out["confirmed"][0]["canonical_id"] == "x:user:liam"
    assert out["confirmed"][0]["said"] == "Liam Fedus is new to your library, and is now an Oracle."
    assert roster.heads(conn) == {"blog:periodic.com", "x:user:liam"}
    assert out["lookalikes"][0]["because"] == "Liam Fedus's X links periodic.com"


def test_reconfirming_an_oracle_whose_head_moved_keeps_it_one_oracle(conn):
    """Confirmed as their X; their site joined later and became the head. Confirming the head
    from the screen again refreshes the row they have, rather than adding a second Oracle the
    next resolve would hold apart."""
    schema.upsert_entity(conn, "x:user:1", name="Ann", identity_links=["https://ann.com"],
                         profile={"handle": "ann"})
    resolve.resolve_entities(conn)
    admit.confirm(conn, canonical_ids=["x:user:1"])
    schema.upsert_entity(conn, "blog:ann.com", identity_links=["https://ann.com"])
    resolve.resolve_entities(conn)
    assert schema.current_canonical(conn, "x:user:1") == "blog:ann.com"
    out = admit.confirm(conn, canonical_ids=["blog:ann.com"])
    assert out["confirmed"][0]["was_already_oracle"]
    resolve.resolve_entities(conn)
    assert [r["canonical_id"] for r in roster.list_oracles(conn)] == ["x:user:1"]
    assert schema.current_canonical(conn, "x:user:1") == "blog:ann.com"
