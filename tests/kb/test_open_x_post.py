"""`open` on an X post's link: the library's copy when it holds the post, else the post and its
author's thread read now from X, with the read a save makes (`ingest_x.read_post`), and nothing
written. Through `reads.kb_open`, the path the `open` tool takes, never the network."""
from __future__ import annotations

import pytest

from pipeline.kb import ingest_x, schema
from pipeline.platforms.x import local as x_local
from pipeline.retrieval.reads import kb_open

URL = "https://x.com/lab/status/1750000000000000000?s=20"
POST = {"id": "1750000000000000000", "url": "https://x.com/lab/status/1750000000000000000",
        "text": "What we found when the step failed halfway.",
        "createdAt": "Tue Jan 23 12:00:00 +0000 2024",
        "author": {"userName": "lab", "name": "The Lab", "id": "1"},
        "entities": {}, "likeCount": 900, "replyCount": 12}
NEXT = {**POST, "id": "1750000000000000001", "text": "And what it means for evals."}


@pytest.fixture()
def conn(kb_home):
    c = schema.connect(kb_home / "opyt.db")
    yield c
    c.close()


def _rows(conn) -> dict:
    """Every table's row count: an open writes none of them."""
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    return {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}


def _boom(*a, **k):
    raise AssertionError("must not be called")


def test_a_post_the_library_lacks_is_read_with_its_thread_and_nothing_is_written(conn,
                                                                                   monkeypatch):
    monkeypatch.setattr(x_local, "has_session", lambda: True)
    monkeypatch.setattr(ingest_x, "_fetch_one_tweet", lambda tid: (dict(POST), [POST, NEXT]))
    before = _rows(conn)
    got = kb_open(URL)
    assert got["stored"] is False and got["kb"] == "me" and "error" not in got
    assert got["source_url"] == POST["url"] and got["body_state"] == "complete"
    assert POST["text"] in got["raw"] and NEXT["text"] in got["raw"]
    assert got["payload"]["posts"] == 2
    assert _rows(conn) == before


def test_a_post_the_library_holds_opens_from_the_library_without_reading_x(conn, monkeypatch):
    schema.upsert_atom(conn, {"atom_id": "x:1750000000000000000", "source_type": "x",
                              "source_url": POST["url"], "description": "kept"})
    conn.commit()
    monkeypatch.setattr(ingest_x, "_fetch_one_tweet", _boom)
    got = kb_open(URL)
    assert got["atom_id"] == "x:1750000000000000000" and got["description"] == "kept"
    assert "stored" not in got


def test_without_an_x_session_the_answer_says_x_is_not_connected(conn, monkeypatch):
    monkeypatch.setattr(x_local, "has_session", lambda: False)
    monkeypatch.setattr(ingest_x, "_fetch_one_tweet", _boom)
    got = kb_open(URL)
    assert got["error"] == ingest_x.NOT_CONNECTED


def test_a_post_x_will_not_give_says_so_and_writes_nothing(conn, monkeypatch):
    monkeypatch.setattr(x_local, "has_session", lambda: True)
    monkeypatch.setattr(ingest_x, "_fetch_one_tweet", lambda tid: (None, None))
    before = _rows(conn)
    assert "could not be read" in kb_open(URL)["error"]
    assert _rows(conn) == before
