"""A topic find saved again by hand stays a topic find (ruled 2026-12-07).

Topics were retired 2026-12-06, and promote-on-save with them on 2026-12-07: an older library's
`entry_mode='frontier'` rows stay stored, outside search and count, and a hand save of one writes
nothing. What fails silently if it breaks:

  • No save path flips the row. Hopper, the adapters a caller can reach without hopper, the
    router and the bookmark import all leave a stored topic find as it was.
  • Hopper tells the truth. It answers `already_present` with the mode the item is stored under,
    never a `user-saved` it did not write, and says what a topic find is.
"""
from __future__ import annotations


import pytest

from pipeline.platforms.x import local as x_local
from pipeline.kb import hopper, ingest_blog, ingest_papers, ingest_x, link_mint, schema


@pytest.fixture()
def conn(kb_home, tmp_path):
    c = schema.connect(tmp_path / "opyt.db")
    yield c
    c.close()


def _seed(conn, atom_id, entry_mode, source_type="blog"):
    schema.upsert_atom(conn, {"atom_id": atom_id, "source_type": source_type,
                              "entry_mode": entry_mode, "raw_hash": "h0"})
    return atom_id


def _row(conn, atom_id):
    return dict(conn.execute("SELECT * FROM atoms WHERE atom_id = ?", (atom_id,)).fetchone())


# ── the call sites ──────────────────────────────────────────────────────────────
_ARTICLE_URL = "https://www.theverge.com/2026/8/1/some-cool-article"
_ARTICLE_ATOM = "blog:theverge.com/2026/8/1/some-cool-article"


def test_hopper_answers_a_topic_find_as_what_it_is_and_writes_nothing(conn, no_deep_probe):
    """It must not report `entry_mode: "user-saved"` while writing nothing: the item is not the
    user's save, and it stays out of search."""
    _seed(conn, _ARTICLE_ATOM, "frontier")
    before = _row(conn, _ARTICLE_ATOM)
    preview = hopper.save(conn, _ARTICLE_URL)
    saved = hopper.save(conn, _ARTICLE_URL, confirm=True)
    assert preview["already_present"] and saved["status"] == "already_present"
    for out in (preview, saved):
        assert out["entry_mode"] == "frontier", out
        assert "topic" in out["note"] and "search" in out["note"]
    assert _row(conn, _ARTICLE_ATOM) == before


def test_hopper_answers_an_oracles_item_with_its_own_mode(conn, no_deep_probe):
    """The same truth for a human-attested item another path stored first: its mode, no note."""
    _seed(conn, _ARTICLE_ATOM, "oracle-footprint")
    out = hopper.save(conn, _ARTICLE_URL, confirm=True)
    assert (out["status"], out["entry_mode"]) == ("already_present", "oracle-footprint")
    assert "note" not in out


def test_the_blog_adapter_leaves_a_topic_find_on_its_own_presence_skip(conn, monkeypatch):
    """Hopper's pre-check is a shortcut, not the guarantee — the adapters re-check, and the
    adapter's own skip is the path a caller that bypasses hopper takes."""
    monkeypatch.setattr(ingest_blog, "_feed_date_map", lambda base: {})
    _seed(conn, _ARTICLE_ATOM, "frontier")
    status, aid = ingest_blog.article_atom_from_url(conn, _ARTICLE_URL,
                                                    entry_mode="user-saved")
    assert (status, aid) == ("present", _ARTICLE_ATOM)
    assert _row(conn, _ARTICLE_ATOM)["entry_mode"] == "frontier"


_TWEET_URL = "https://x.com/karpathy/status/1750000000000000000"
_TWEET_ATOM = "x:1750000000000000000"


def test_the_x_adapter_leaves_a_topic_find_on_its_presence_skip(conn):
    _seed(conn, _TWEET_ATOM, "frontier", source_type="x")
    status, aid = ingest_x.x_atom_from_url(conn, _TWEET_URL)
    assert (status, aid) == ("present", _TWEET_ATOM)
    assert _row(conn, _TWEET_ATOM)["entry_mode"] == "frontier"


def test_the_paper_policy_b_skip_leaves_a_topic_find(conn):
    """Policy B skips an immutable paper before the paid fetch, and writes nothing."""
    paper = {"paperId": "S2ABC", "externalIds": {"ArXiv": "2501.00002"}, "title": "T"}
    aid = ingest_papers.paper_atom_id(paper)
    _seed(conn, aid, "frontier", source_type="paper")
    assert ingest_papers.atomize_paper(conn, paper, entry_mode="user-saved") is None
    assert _row(conn, aid)["entry_mode"] == "frontier"


def test_the_router_leaves_a_topic_find_on_its_pre_check(conn):
    _seed(conn, "github:owner/name", "frontier", source_type="github")
    res = link_mint.mint_artifact(conn, "https://github.com/owner/name", "github",
                                    entry_mode="user-saved")
    assert res["status"] == "present"
    assert _row(conn, "github:owner/name")["entry_mode"] == "frontier"


# ── the X bookmark import ───────────────────────────────────────────────────────
def test_the_bookmark_import_leaves_a_topic_find_it_skips(kb_home, monkeypatch):
    """A saved post whose atom is already stored is not rewritten, and keeps its mode.

    Driven by saving the post TWICE with the atom made a topic find in between, because that is
    the real shape — the second save reaches the already-resolved skip, which is where a topic
    find the user has bookmarked would sit.
    """
    from datetime import datetime, timedelta, timezone
    import pipeline.ingestion.x_render as twapi_mod
    import pipeline.kb.derive as derive

    now = datetime.now(timezone.utc)
    norm = {"id": "recent", "isReply": False, "replyCount": 0, "text": "post",
            "createdAt": (now - timedelta(days=30)).strftime("%a %b %d %H:%M:%S +0000 %Y"),
            "url": "https://x.com/u/recent", "entities": {"urls": []},
            "extendedEntities": {"media": []}}
    monkeypatch.setattr(x_local, "read_x_cookies", lambda: {})
    monkeypatch.setattr(x_local, "auth_headers", lambda *a, **k: {})
    monkeypatch.setattr(twapi_mod, "tweet_to_markdown",
                        lambda n, article=None, thread_tweets=None, source=None,
                        footer_label=None: "body recent")
    monkeypatch.setattr(derive, "derive_x", lambda n: {
        "who_id": "x:user:1", "who_name": "U", "who_handle": "u", "who_site": None,
        "when_ts": "2024-01-01T00:00:00Z", "when_precision": "second",
        "source_tags": [], "about_entities": [], "description": "d"})

    from tests.kb.saved_x_support import save
    c = schema.connect()
    assert save(c, dict(norm)) == ["saved"]
    c.execute("UPDATE atoms SET entry_mode = 'frontier' WHERE atom_id = 'x:recent'")
    c.commit()
    # A later walk offers it again: the post's input changed, so it is owed once more.
    assert save(c, dict(norm, text="post, edited")) == ["present"]  # no rewrite
    assert _row(c, "x:recent")["entry_mode"] == "frontier"
    c.close()
