"""The paper-corpus lookback window. Offline: no request leaves the process."""
from __future__ import annotations

import pytest

from pipeline.platforms.papers import openalex
from pipeline.kb import schema
from pipeline.oracles import windows
from pipeline.timeparse import utc_now
from pipeline.oracles import roster
from pipeline.oracles import topics


@pytest.fixture()
def conn(kb_home, tmp_path):
    c = schema.connect(tmp_path / "opyt.db")
    yield c
    c.close()


def _scholar_oracle(conn, cid="openalex:A5043841592"):
    schema.upsert_entity(conn, cid, name="F. Arnold")
    roster.upsert_oracle(conn, cid, name="F. Arnold")
    conn.commit()
    return cid


# ── the window ───────────────────────────────────────────────────────────────────

def test_the_scholar_selector_follows_the_web_shape_not_the_x_one():
    """A published corpus is durable, like a blog archive and unlike a timeline, so a short
    default would truncate a body of work rather than trim a stream. No ceiling either — what
    bounds this pull is embed spend per work, and the pull is abstract-only."""
    assert windows.SCHOLAR_LOOKBACK_PRESETS["all"] is None       # 'all' is a real preset
    assert "6mo" not in windows.SCHOLAR_LOOKBACK_PRESETS         # no short default to fall into


def test_an_unknown_scholar_preset_widens_and_an_unknown_x_preset_refuses():
    """The asymmetry is deliberate. On this selector None means "no lower bound", so a
    fallthrough widens. On the X selector None means the adapter's own 183-day default, so a
    fallthrough there would silently turn a request for a narrow window into the widest pull."""
    assert windows.since("scholar", "nonsense", utc_now()) is None

    with pytest.raises(ValueError):
        windows.since("x", "nonsense", utc_now())


def test_the_ingest_path_finds_the_author_id_without_a_network_call(conn, monkeypatch):
    """A missing or failed count must not also cost the pull — the id is on disk either way."""
    cid = _scholar_oracle(conn)
    monkeypatch.setattr(openalex.OpenAlexClient, "_call",
                        lambda self, *a, **k: pytest.fail("the ingest path must not call out"))

    assert topics._openalex_id(conn, cid) == "A5043841592"
