"""The four library writes as the web gives them: what is answered for each way a call can stand,
and the local tools' own answers with the lines for the Mac's host left out.

`answered` is a decision, checked with plain values. The local answers are made here by the local
tools themselves, registered as the Mac's server registers them over a seeded store of their own,
so a line a local tool starts writing for its own host fails here until the web's answer drops it.
"""
from __future__ import annotations

import json
import re

import pytest

from mcp_server.forget_tools import register_forget_tools
from mcp_server.hopper_tools import register_hopper_tools
from mcp_server.oracle_tools import register_oracle_tools
from pipeline.kb import schema
from pipeline.oracles import reference
from pipeline.platforms import connections
from pipeline.worker import liveness
from service import library_writes, line
from tests.kb.test_export import _corpus

# How a write is done, and the local tools the web does not have, `latest` among them. `oracle` is
# a web tool, but not its `force`.
HOW = re.compile(r"\bMacs?\b|queue|\bthe line\b|check[- ]in|onboard|force="
                 r"|\blook\(|worker|background|latest|\binstall|served copy|\bpush\b"
                 r"|delete_atoms|source=|checked")


def texts(value) -> list[str]:
    """Every string in an answer."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in texts(v)]
    if isinstance(value, list):
        return [t for v in value for t in texts(v)]
    return []


def done(tool: str, args: dict, got: dict) -> dict:
    """The web's answer for a call the Mac answered with `got`."""
    return library_writes.answered(tool, args, line.Result(line.DONE, got))


class Registry:
    """What the local tools register with: each tool's function by its name."""

    def __init__(self):
        self.tools = {}

    def tool(self, **kw):
        def keep(fn):
            self.tools[fn.__name__] = fn
            return fn
        return keep


@pytest.fixture()
def local(tmp_path, monkeypatch):
    """`local(tool, **args)`: the answer the Mac would post, from the local tool itself, over the
    wire's JSON. The install shares, and its worker says the pulls are running, which is when
    the local answers say the most about the Mac."""
    monkeypatch.setenv("OPYT_HOME", str(tmp_path / "mac"))
    monkeypatch.setenv("OPYT_SERVICE_TOKEN", "an-owner-token")
    monkeypatch.setattr("pipeline.worker.job_queue.request_now", lambda *a, **k: True)
    monkeypatch.setattr(liveness, "repair_or_report_cached", lambda **kw: {"ok": True})
    monkeypatch.setattr(connections, "_connected_x", lambda: True)
    conn = schema.connect()
    _corpus(conn)
    conn.close()
    registry = Registry()
    for register in (register_hopper_tools, register_forget_tools, register_oracle_tools):
        register(registry)
    return lambda tool, **args: json.loads(json.dumps(registry.tools[tool](**args)))


# ── what is answered, by how the call stands ───────────────────────────────────────────

@pytest.mark.parametrize("tool, args", [
    ("hopper", {"reference": "https://example.com/a", "confirm": True}),
    ("forget", {"atom_id": "x:1", "confirm": True}),
    ("oracle", {"action": "confirm", "add_handles": ["@karpathy"]}),
    ("oracle", {"action": "ingest", "canonical_ids": ["x:user:1"]}),
])
def test_a_change_is_being_made_or_will_be_and_only_that_sentence_names_the_computer(tool, args):
    working = library_writes.answered(tool, args, line.Result(line.RUNNING, None))
    later = library_writes.answered(tool, args, line.Result(line.WAITING, None))
    assert working["status"] == "working" and "computer" not in working["message"]
    assert not HOW.search(working["message"])
    assert later["status"] == "later" and set(later) == {"status", "message"}
    if tool == "oracle":      # ruled 2026-12-06: who, and the Mac, by name
        assert later["message"].endswith("when your Mac is next on.")
    else:
        assert later["message"].endswith("when your computer is next on.")
        assert not HOW.search(later["message"])


_AWAY = library_writes.Away(seen=1_000_000.0 - 3 * 3600, now=1_000_000.0,
                            names={"x:user:7": "Gavin Baker"})


@pytest.mark.parametrize("args, said", [
    ({"action": "confirm", "canonical_ids": ["x:user:7"]},
     "Gavin Baker will be added when your Mac is next on. It was last on 3 hours ago."),
    ({"action": "confirm", "canonical_ids": ["x:user:7"], "add_handles": ["@patrick_oshag"]},
     "Gavin Baker and @patrick_oshag will be added when your Mac is next on. It was last on 3 "
     "hours ago."),
    ({"action": "confirm", "canonical_ids": ["x:user:8"]},       # not in the served copy
     "x:user:8 will be added when your Mac is next on. It was last on 3 hours ago."),
    ({"action": "ingest", "canonical_ids": ["x:user:7"]},
     "Opyt will ask again for Gavin Baker's writing when your Mac is next on. It was last on 3 "
     "hours ago."),
    ({"action": "ingest"},
     "Opyt will ask again for your Oracles' writing when your Mac is next on. It was last on 3 "
     "hours ago."),
    ({"action": "merge", "canonical_ids": ["x:user:7", "x:user:8"]},
     "Gavin Baker and x:user:8 will be made one Oracle when your Mac is next on. It was last on "
     "3 hours ago."),
    ({"action": "decline", "canonical_ids": ["x:user:7"]},
     "Gavin Baker's websites will stay links, not pulled, when your Mac is next on. It was last "
     "on 3 hours ago."),
])
def test_a_change_to_people_left_for_the_mac_names_who_and_when_it_was_last_on(args, said):
    later = library_writes.answered("oracle", args, line.Result(line.WAITING, None), _AWAY)
    assert later == {"status": "later", "message": said}


@pytest.mark.parametrize("ago, said", [
    (None, "It has not been on since Opyt was linked here."),
    (90, "It was last on 2 minutes ago."),
    (3600, "It was last on an hour ago."),
    (3 * 86400, "It was last on 3 days ago."),
])
def test_when_the_mac_was_last_on_is_said_as_a_person_says_it(ago, said):
    now = 1_000_000.0
    assert library_writes.last_on(None if ago is None else now - ago, now) == said


def test_a_confirm_left_for_the_mac_reads_when_it_was_last_on(monkeypatch):
    """The flow gathers the last-seen time from the line and names from the served copy; with
    no served copy the ids stand in, and the answer still goes out."""
    async def waiting(owner, tool, args, **kw):
        return line.Result(line.WAITING, None)
    monkeypatch.setattr(line, "call", waiting)
    monkeypatch.setattr(line, "last_seen", lambda owner: 1_000.0)
    monkeypatch.setattr(library_writes.time, "time", lambda: 1_000.0 + 5 * 3600)
    import asyncio
    got = asyncio.run(library_writes.oracle("no-such-library", "confirm",
                                            canonical_ids=["x:user:7"]))
    assert got == {"status": "later", "message": "x:user:7 will be added when your Mac is next "
                                                 "on. It was last on 5 hours ago."}


def test_a_failed_call_gives_the_macs_reason_or_the_tools_own_sentence():
    args = {"reference": "https://example.com/a", "confirm": True}
    assert library_writes.answered("hopper", args, line.Result(
        line.FAILED, {"message": "That page could not be reached."})) == {
            "status": "failed", "message": "That page could not be reached."}
    assert library_writes.answered("hopper", args, line.Result(line.FAILED, {})) == {
        "status": "failed", "message": "The link could not be saved."}


# ── the local tools' own answers, as the web gives them ────────────────────────────────

def test_a_saved_link_is_answered_as_the_local_tool_answers_it(local):
    for link in ("https://github.com/root/agentkit", "not a link",
                 "https://www.youtube.com/watch?v=abc"):
        args = {"reference": link, "confirm": True}
        got = local("hopper", **args)
        assert got["status"] in ("already_present", "unroutable")
        assert done("hopper", args, got) == got
        assert not any(HOW.search(t) for t in texts(got)), got


def test_a_removed_item_keeps_the_local_consent_without_the_served_copy_sentence(local):
    args = {"atom_id": "x:1", "confirm": True}
    preview = local("forget", atom_id="x:1")
    got = local("forget", **args)
    assert got["status"] == "forgotten" and got["shared"] is True
    assert "served copy" in got["consent"][-1], "what the Mac's own host is told"

    said = done("forget", args, got)
    assert said == {"status": "forgotten", "scope": "atom", "atom_id": "x:1",
                    "description": "x:1 card", "who_id": "x:user:1", "when_ts": "2025-01-15",
                    "source_url": "https://example/x:1", "consent": preview["consent"][:-1]}
    assert any("bookmarks" in s for s in said["consent"]), "how it can come back is still said"
    assert not any(HOW.search(t) for t in texts(said)), said


def test_several_removed_items_are_answered_the_same_way(local):
    args = {"atom_ids": ["x:2", "blog:home"], "confirm": True}
    said = done("forget", args, local("forget", **args))
    assert said["status"] == "forgotten" and [a["atom_id"] for a in said["atoms"]] == [
        "x:2", "blog:home"]
    assert said["consent"][0] == "This removes these 2 atoms."
    assert set(said) == {"status", "scope", "atoms", "consent"}
    assert not any(HOW.search(t) for t in texts(said)), said

    missing = {"atom_ids": ["x:1", "nope:1"], "confirm": True}
    refused = local("forget", **missing)
    assert refused["status"] == "not_found" and done("forget", missing, refused) == refused


def test_an_oracle_no_longer_followed_is_answered_with_the_sentences_true_here(local):
    args = {"oracle": "@alice", "confirm": True}
    got = local("forget", **args)
    assert got["status"] == "forgotten" and "delete_atoms" in " ".join(got["consent"])

    said = done("forget", args, got)
    assert said == {
        "status": "forgotten", "scope": "oracle", "canonical_id": "x:user:1", "name": "Alice",
        "atoms_kept": 1,
        "consent": ["This stops tracking one Oracle: Alice (x:user:1).",
                    "Their 1 existing atoms, identity records and trust roots remain.",
                    "Future scheduled refreshes will not select this person. Removal takes "
                    "effect at once: whatever a running refresh brings in after it is not kept. "
                    "Bookmarks and separately saved links can still arrive.",
                    "Adding this Oracle again starts a new subscription."]}
    assert set(said["consent"]) < {s if "delete_atoms" not in s else s.split(" Remove")[0]
                                   for s in got["consent"]}, "each is the local tool's own"
    assert not any(HOW.search(t) for t in texts(said)), said

    nobody = {"oracle": "nobody we follow", "confirm": True}
    assert done("forget", nobody, local("forget", **nobody))["status"] == "not_found"


def test_a_confirm_is_answered_without_where_the_pull_stands_on_the_mac(local):
    args = {"action": "confirm", "add_handles": ["@alice"]}
    got = local("oracle", **args)
    assert "Keep your Mac open" in got["message"] and "oracle(action='progress')" in got["message"]

    said = done("oracle", args, got)
    assert said == {"status": "ok",
                    **{k: v for k, v in got.items() if k not in ("message", "picks")}}
    assert said["confirmed"][0]["said"] == "Alice was already one of your Oracles."
    assert not any(HOW.search(t) for t in texts(said)), said


def test_an_ingest_is_answered_without_where_the_pull_stands_on_the_mac(local):
    args = {"action": "ingest", "canonical_ids": ["x:user:1"], "x_lookback": "since_last"}
    got = local("oracle", **args)
    said = done("oracle", args, got)
    assert said["status"] == "ok" and "picks" not in said and "message" not in said
    assert not any(HOW.search(t) for t in texts(said)), said


def test_a_person_who_cannot_be_added_is_answered_with_the_local_reason(local):
    args = {"action": "confirm", "add_handles": ["https://github.com/karpathy"]}
    got = local("oracle", **args)
    said = done("oracle", args, got)
    assert said["status"] == "ok" and said["confirmed"] == []
    assert said["refused"] == got["refused"] and said["refused"][0]["reason"]
    bad_window = {"action": "confirm", "add_handles": ["@alice"], "x_lookback": "1y"}
    assert done("oracle", bad_window, local("oracle", **bad_window))["status"] == "error"
    for url in ("https://github.com/karpathy", "https://x.com/karpathy",
                "https://scholar.google.com/citations?user=abc", "https://www.youtube.com/@x"):
        assert not HOW.search(reference.unsupported_root(url) or ""), url


@pytest.mark.parametrize("action", ["screen", "candidates", "progress", "map"])
def test_a_list_of_people_is_the_local_answer(local, action):
    args = {"action": action}
    got = local("oracle", **args)
    assert done("oracle", args, got) == got


def test_a_stuck_step_is_kept_only_when_the_web_can_take_it():
    """`onboard` and `force` are the Mac's; a venue's subject ask is an `oracle` call the web
    has."""
    topics = ("oracle(action='ingest', canonical_ids=['openalex:S7']) for the subject list, "
              "then again with the chosen ids as scholar_topics=[...]")
    got = {"picks": [
        {"canonical_id": "x:user:1", "stuck": {"cause": "x_session", "step": "onboard(source='x')"}},
        {"canonical_id": "x:user:2", "stuck": {"cause": "discovery_failed", "detail": "timeout",
                                               "step": "oracle(action='ingest', "
                                                       "canonical_ids=['x:user:2'], force=True)"}},
        {"canonical_id": "openalex:S7", "stuck": {"cause": "needs_topics", "step": topics}},
        {"canonical_id": "x:user:3", "stuck": None}]}
    said = done("oracle", {"action": "progress"}, got)
    assert [p["stuck"] for p in said["picks"]] == [
        {"cause": "x_session"}, {"cause": "discovery_failed", "detail": "timeout"},
        {"cause": "needs_topics", "step": topics}, None]


def test_a_mac_too_old_to_run_a_tool_from_the_web_is_answered_with_update_opyt():
    refused = {"status": "refused", "message": "Opyt does not run 'oracle' from the web."}
    for args in ({"action": "confirm", "add_handles": ["@a"]}, {"action": "screen"}):
        assert library_writes.answered("oracle", args, line.Result(line.FAILED, refused)) == {
            "status": "failed", "message": library_writes._UPDATE}
    other = {"status": "refused", "message": "Opyt does not take force for oracle from the web."}
    assert library_writes.answered("oracle", {"action": "ingest"},
                                   line.Result(line.FAILED, other))["message"] == other["message"]


# ── an outcome nobody waited for, in one line ──────────────────────────────────────────

@pytest.mark.parametrize("tool, args, state, got, line_said", [
    ("hopper", {"reference": "https://a.example"}, line.DONE, {"status": "saved"},
     "https://a.example is saved in the library."),
    ("hopper", {"reference": "https://a.example"}, line.DONE, {"status": "already_present"},
     "https://a.example was already in the library."),
    ("hopper", {"reference": "https://a.example"}, line.DONE,
     {"status": "failed", "detail": "could not fetch or identify that as a paper."},
     "https://a.example was not saved: could not fetch or identify that as a paper."),
    ("hopper", {"reference": "https://a.example"}, line.FAILED, {},
     "https://a.example was not saved: The link could not be saved."),
    ("forget", {"atom_id": "x:1"}, line.DONE,
     {"status": "forgotten", "scope": "atom", "atom_id": "x:1", "description": "A post on rollups"},
     "A post on rollups is removed from the library."),
    ("forget", {"atom_ids": ["x:1", "x:2"]}, line.DONE,
     {"status": "forgotten", "scope": "atoms", "atoms": [{"atom_id": "x:1"}, {"atom_id": "x:2"}]},
     "2 items are removed from the library."),
    ("forget", {"atom_id": "x:1"}, line.DONE, {"status": "not_found", "scope": "atom"},
     "x:1 was not found in the library, so nothing was removed."),
    ("forget", {"oracle": "@alice"}, line.DONE,
     {"status": "forgotten", "scope": "oracle", "canonical_id": "x:user:1", "name": "Alice",
      "atoms_kept": 1, "consent": []},
     "Alice is no longer followed."),
    ("forget", {"oracle": "Sam"}, line.DONE,
     {"status": "ambiguous", "message": "Choose one canonical_id and preview it again."},
     "Sam was not removed: Choose one canonical_id and preview it again."),
    ("oracle", {"action": "confirm", "add_handles": ["@karpathy", "@nobody", "https://x.com/a"]},
     line.DONE,
     {"confirmed": [{"canonical_id": "x:user:9", "name": "Andrej Karpathy",
                     "said": "Andrej Karpathy is new to your library, and is now an Oracle."}],
      "refused": [{"handle": "https://x.com/a", "reason": "pass the bare @handle instead"}],
      "unresolved": ["@nobody"], "unknown": []},
     "Andrej Karpathy is new to your library, and is now an Oracle. https://x.com/a was not "
     "added: pass the bare @handle instead. @nobody could not be found, so it was not added."),
    ("oracle", {"action": "confirm"}, line.DONE,
     {"error": "confirm needs canonical_ids=[...] (kept picks) and/or add_handles=[...]"},
     "Your people were not changed: confirm needs canonical_ids=[...] (kept picks) and/or "
     "add_handles=[...]"),
    ("oracle", {"action": "ingest", "canonical_ids": ["x:user:9"]}, line.DONE,
     {"picks": [], "needs_topics": []}, "Opyt asked again for their writing."),
    ("oracle", {"action": "screen"}, line.DONE, {"groups": []},
     "Your people's screen is ready: `status` returns it."),
    ("oracle", {"action": "merge", "canonical_ids": ["x:user:9", "blog:a.com"]}, line.DONE,
     {"merged": "blog:a.com", "name": "Ann", "said": "Ann and A are now one Oracle, Ann."},
     "Ann and A are now one Oracle, Ann."),
    ("oracle", {"action": "merge", "canonical_ids": ["x:user:9"]}, line.DONE,
     {"error": "merge takes exactly two canonical_ids"},
     "Your people were not changed: merge takes exactly two canonical_ids"),
    ("oracle", {"action": "decline", "canonical_ids": ["x:user:9"]}, line.DONE,
     {"declined": [{"canonical_id": "x:user:9", "name": "Ann", "sites": ["ann.dev"]}],
      "said": "ann.dev stays a link: Opyt won't pull it or ask again."},
     "ann.dev stays a link: Opyt won't pull it or ask again."),
])
def test_an_outcome_nobody_waited_for_is_one_plain_line(monkeypatch, tool, args, state, got,
                                                        line_said):
    ended = [{"tool": tool, "args": args, "state": state, "answer": got}]
    monkeypatch.setattr(line, "untold", lambda owner: ended)
    assert library_writes.earlier("a-library") == [line_said]
    assert not HOW.search(line_said)
