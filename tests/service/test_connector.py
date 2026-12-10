"""The connector: a Google account reads its own library's served copy, counted, and asks for
changes to the library, which its Mac makes.

The export, the upload and the reads are the real ones (`conftest.svc`). Google sign-in is the
one stand-in: `connector._caller_sub` is what `GoogleProvider` would have verified. For the three
library writes the Mac is a thread that takes each call through the real routes
(`conftest.Mac`) and answers in the local tools' own shapes.
"""
from __future__ import annotations

import asyncio
import re
import time
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from mcp_server import line as mac_line
from pipeline import answer_size
from pipeline.kb import schema
from pipeline.oracles import roster
from pipeline.platforms import connections
from pipeline.retrieval import reads as kb_reads
from pipeline.sharing import agent_invite, desktop_only, invite, page_words
from pipeline.worker import liveness
from service import (connector, db, grants, library_writes, line, mac_reads, publications,
                     reading, tokens, usage)
from tests.service.conftest import LABEL, Mac

SUB = "google-123"


def call(tool: str, **args) -> dict:
    async def run():
        async with Client(connector.build()) as client:
            return (await client.call_tool(tool, args)).structured_content
    return asyncio.run(run())


def link(sub: str, owner: str) -> None:
    conn = db.connect()
    conn.execute("INSERT INTO accounts (google_sub, owner) VALUES (?, ?)", (sub, owner))
    conn.commit()
    conn.close()


def reads(owner: str) -> int:
    conn = db.connect()
    try:
        return usage.total_reads(conn, owner)
    finally:
        conn.close()


@pytest.fixture()
def signed_in(monkeypatch):
    monkeypatch.setattr(connector, "_caller_sub", lambda: SUB)


def test_an_account_with_no_library_is_told_where_to_set_one_up(svc, signed_in):
    for tool, args in (("search", {"query": "agent"}), ("status", {})):
        got = call(tool, **args)
        assert got["status"] == "no_library" and connector.SETUP_URL in got["message"]


def test_a_linked_library_not_uploaded_yet_says_so(svc, signed_in):
    link(SUB, "not-uploaded")
    assert call("search", query="agent")["status"] == "not_arrived"


def test_search_is_keyword_only_over_the_linked_library(svc, signed_in):
    link(SUB, svc.owner)
    got = call("search", query="autonomous")
    assert got["hits"]
    assert all(h["kb"] == svc.owner for h in got["hits"])


def test_every_read_is_counted_and_makes_the_builder_owe_a_push(svc, signed_in):
    link(SUB, svc.owner)
    before = publications.publish_demand(svc.owner)["reads_since_last_upload"]
    hit = call("search", query="autonomous")["hits"][0]
    call("open", atom_id=hit["atom_id"])
    call("search", count=True)
    call("search", date_from="2000-01-01")
    assert reads(svc.owner) == 4
    assert publications.publish_demand(svc.owner)["reads_since_last_upload"] == before + 4


def test_own_answers_with_items_say_how_to_make_something_readable(svc, signed_in):
    link(SUB, svc.owner)
    hit = call("search", query="autonomous")
    assert hit["readable"] == page_words.READABLE
    assert call("open", atom_id=hit["hits"][0]["atom_id"])["readable"] == page_words.READABLE
    assert "readable" not in call("search", query="zzzunmatched")


def test_a_counting_search_answers_what_the_library_holds(svc, signed_in):
    """`search(count=True)` took over the deleted `aggregate`: counts over every match, the
    filters search takes (`who` included), and a call mixing the modes is refused."""
    link(SUB, svc.owner)
    whole = call("search", count=True)
    assert whole["total"] == kb_reads.kb_aggregate(kb=svc.owner)["total"] > 0
    assert call("search", count=True, date_to="1990")["total"] == 0
    assert call("search", count=True, who="@nobody-here")["resolved_who"] == []
    with pytest.raises(ToolError, match="Drop `query` to count"):
        call("search", count=True, query="autonomous")


def test_status_is_not_a_read(svc, signed_in):
    link(SUB, svc.owner)
    got = call("status")
    assert got["status"] == "ready" and got["items"] > 0 and got["search"] == "keyword"
    assert reads(svc.owner) == 0


def test_what_is_new_is_a_search_with_a_date_range_and_no_query(svc, signed_in):
    """The newest items first by publication date, each with its link, and paged like any
    search: the next page continues the same order."""
    link(SUB, svc.owner)
    first = call("search", date_from="2000-01-01", k=2, offset=0)
    days = [h["when_ts"] for h in first["hits"]]
    assert len(days) == 2 and days == sorted(days, reverse=True)
    assert all(h["cite"] for h in first["hits"])
    nxt = call("search", date_from="2000-01-01", k=2, offset=first["next_offset"])
    assert {h["atom_id"] for h in nxt["hits"]}.isdisjoint(h["atom_id"] for h in first["hits"])
    assert all(h["when_ts"] <= days[-1] for h in nxt["hits"])


def test_a_search_with_neither_a_query_nor_a_date_is_refused_in_one_sentence(svc, signed_in):
    link(SUB, svc.owner)
    with pytest.raises(Exception, match="Pass `query`"):
        call("search", who="@someone")
    assert reads(svc.owner) == 0


def test_another_account_never_reads_this_library(svc, monkeypatch):
    link(SUB, svc.owner)
    monkeypatch.setattr(connector, "_caller_sub", lambda: "someone-else")
    assert call("search", query="autonomous")["status"] == "no_library"


def test_an_unsigned_call_reads_nothing(svc):
    link(SUB, svc.owner)
    assert call("search", count=True)["status"] == "no_library"


def test_the_reads_are_declared_reads_and_only_unshare_and_forget_are_destructive():
    """Pinned as sets, so a tool that changes sides, or a new one, is a decision made here."""
    async def listed():
        async with Client(connector.build()) as client:
            return await client.list_tools()
    tools = asyncio.run(listed())
    writes = {"reader_view", "share", "unshare", "hopper", "forget", "oracle", "accept"}
    assert {t.name for t in tools} == {"search", "open", "status",
                                       "reader_views", "look"} | writes
    assert len(tools) == 12
    for t in tools:
        # By alias: the field names differ between the MCP SDK here and the service box's.
        hints = t.annotations.model_dump(by_alias=True)
        assert t.annotations.title, t.name
        assert hints["readOnlyHint"] is (t.name not in writes), t.name
        assert hints["destructiveHint"] is (t.name in {"unshare", "forget"}), t.name
    titles = {t.name: t.annotations.title for t in tools}
    assert (titles["hopper"], titles["forget"], titles["oracle"]) == (
        "Save a link", "Forget an item or Oracle", "Choose Oracles")
    # A link is read, a person looked up and a subject searched outside the library.
    open_world = {t.name for t in tools if t.annotations.model_dump(by_alias=True)["openWorldHint"]}
    assert {"hopper", "oracle", "look"} <= open_world and "forget" not in open_world


def test_the_no_library_answer_names_every_app_opyt_installs_into(svc, signed_in):
    message = call("status")["message"]
    for app in ("Claude Desktop", "Claude Code", "ChatGPT Desktop", "Codex"):
        assert app in message
    assert "connect Opyt to Google" in message and "same Google account" in message
    assert connector.SETUP_URL == "https://useopyt.com/connector.html"


def test_each_account_reads_only_the_library_linked_to_it(svc, monkeypatch):
    """Two libraries on the service, two Google accounts: every hit, open and count stays with
    the caller's own."""
    other = tokens.mint_token("other", "owner")
    svc.client.post("/v1/upload/other", content=svc.export.read_bytes(),
                    headers={"Authorization": f"Bearer {other}"})
    link(SUB, svc.owner)
    link("google-other", "other")
    for sub, mine in ((SUB, svc.owner), ("google-other", "other")):
        monkeypatch.setattr(connector, "_caller_sub", lambda sub=sub: sub)
        hits = call("search", query="autonomous")["hits"]
        assert hits and {h["kb"] for h in hits} == {mine}
        assert call("open", atom_id=hits[0]["atom_id"])["kb"] == mine
        assert call("search", count=True)["kb"] == mine
        assert {h["kb"] for h in call("search", date_from="2000-01-01")["hits"]} == {mine}
    assert reads(svc.owner) == 4 and reads("other") == 4


def test_search_notices_read_as_the_owners_own_library(svc, signed_in):
    """The served-copy notice ("not your own; pass kb to open") is false here, and an unknown
    author is stated, not answered with an instruction to search the web."""
    link(SUB, svc.owner)
    plain = call("search", query="autonomous")
    assert all(n["code"] != "foreign_kb" for n in plain["notices"])

    unknown = call("search", query="autonomous", who="nobody-we-follow")
    said = {n["code"]: n["message"] for n in unknown["notices"]}
    assert "nobody-we-follow" in said["who_unresolved"]
    assert "web" not in said["who_unresolved"] and "kb=" not in " ".join(said.values())


def test_search_narrows_to_one_person_by_id(svc, signed_in):
    link(SUB, svc.owner)
    everyone = call("search", query="agent", k=20)
    assert len({h["who_id"] for h in everyone["hits"]}) > 1
    got = call("search", query="agent", who_id="github:root", k=20)
    assert got["hits"] and {h["who_id"] for h in got["hits"]} == {"github:root"}


def test_nothing_the_connector_says_names_muse_or_scripts_the_model():
    """§3.2/§4.3: descriptions and fixed answers are factual, and the connector is not presented
    as part of any one client."""
    async def listed():
        async with Client(connector.build()) as client:
            return await client.list_tools()
    texts = [t.description or "" for t in asyncio.run(listed())]
    texts += [connector._INSTRUCTIONS, connector._NO_LIBRARY, connector._NOT_ARRIVED]
    for text in texts:
        assert "Muse" not in text and "SAY" not in text, text


def test_the_server_names_itself_as_opyt():
    """What FastMCP's consent page shows before Google's: the name, linked to the site, and the
    icon."""
    mcp = connector.build()
    assert mcp.name == "Opyt" and mcp.website_url == connector.SITE_URL
    assert [i.src for i in mcp.icons] == [connector.ICON_URL]


def test_a_long_item_is_read_in_pages(svc, signed_in, monkeypatch):
    """A client takes 50,000 to 150,000 characters per tool answer, and a library holds items
    longer than that, so `open` answers the text in parts instead of cutting it off, each part
    saying first that it is one."""
    link(SUB, svc.owner)
    monkeypatch.setattr(answer_size, "TEXT_PART", 20)
    atom = call("search", query="autonomous")["hits"][0]["atom_id"]
    first = call("open", atom_id=atom)
    assert 0 < len(first["raw"]) <= 20 and first["next_offset"] == len(first["raw"])
    assert first["raw_chars"] > 20 and list(first)[0] == "part"

    text, page = first["raw"], first
    while page["next_offset"] is not None:
        page = call("open", atom_id=atom, offset=page["next_offset"])
        text += page["raw"]
    assert len(text) == first["raw_chars"] and page["body_state"] == "partial"


def test_an_offset_past_the_text_says_so_and_is_not_a_read(svc, signed_in):
    link(SUB, svc.owner)
    atom = call("search", query="autonomous")["hits"][0]["atom_id"]
    before = reads(svc.owner)
    got = call("open", atom_id=atom, offset=10_000_000)
    assert "outside this item's text" in got["error"] and "next_offset" in got["error"]
    assert reads(svc.owner) == before


def test_search_pages_continue_one_ranking(svc, signed_in, monkeypatch):
    """More results than one answer holds come in pages: the pages, joined, are the ranking a
    single deep search returns, and the notice says how to get the next page."""
    link(SUB, svc.owner)
    monkeypatch.setattr(reading, "K_MAX", 2)
    whole = [h["atom_id"] for h in reading.reads.run_kb_search(
        "agent framework autonomous tools", k=50, kb=svc.owner)["hits"]]
    assert len(whole) > 2, "the fixture must match more than one page"

    seen, offset, first = [], 0, None
    while offset is not None:
        got = call("search", query="agent framework autonomous tools", k=2, offset=offset)
        first = first or got
        seen += [h["atom_id"] for h in got["hits"]]
        offset = got["next_offset"]
    assert seen == whole
    cut = next(n for n in first["notices"] if n["code"] == "results_truncated")
    assert "Pass offset=2" in cut["message"] and "raise k" not in cut["message"]


def test_a_search_offset_past_the_depth_says_so_and_is_not_a_read(svc, signed_in):
    link(SUB, svc.owner)
    before = reads(svc.owner)
    got = call("search", query="agent", offset=reading.SEARCH_DEPTH_MAX)
    assert "outside" in got["error"] and "next_offset" in got["error"]
    assert reads(svc.owner) == before

# ── reader_view: the one write ───────────────────────────────────────────────────────────

def test_a_reader_view_takes_the_items_and_the_hosts_title_note_and_answer():
    """docs/plans/2026-12-07-reader-view-title-and-summary-back.md: the host's title and summary
    are back on the web."""
    async def params():
        async with Client(connector.build()) as client:
            tools = {t.name: t for t in await client.list_tools()}
        # The wire name, which mcp 1.x and 2.x share (their attribute names differ).
        return set(tools["reader_view"].model_dump(by_alias=True)["inputSchema"]["properties"])
    assert asyncio.run(params()) == {"atom_ids", "title", "note", "answer", "delete"}


def test_a_page_of_the_linked_librarys_items_is_made_and_read_at_its_link(svc, signed_in,
                                                                         monkeypatch):
    monkeypatch.setenv(connector.BASE_URL_ENV, "https://api.test")
    link(SUB, svc.owner)
    got = call("reader_view", atom_ids=["x:1", "nope:1", "substack:post1"], title="Rollups",
               answer="Rollups got **cheap**.")
    assert got["status"] == "made" and got["missing"] == ["nope:1"]
    assert "do not also make an artifact" in got["message"]
    assert got["url"].startswith("https://api.test/p/") and "1 of the ids" in got["message"]
    assert "kept until they take it down" in got["message"]
    html = svc.client.get(got["url"].removeprefix("https://api.test")).text
    assert "<h1>Rollups</h1>" in html and "2 sources" in html
    assert "<strong>cheap</strong>" in html
    # Read through the served copy, so each item counts as a read.
    assert reads(svc.owner) == 3


def test_a_page_of_nothing_in_the_library_is_not_made(svc, signed_in):
    link(SUB, svc.owner)
    got = call("reader_view", atom_ids=["nope:1"], title="x")
    assert got["status"] == "not_found" and got["missing"] == ["nope:1"]


def test_only_the_account_whose_library_made_a_page_takes_it_down(svc, signed_in, monkeypatch):
    link(SUB, svc.owner)
    path = call("reader_view", atom_ids=["x:1"], title="x")["url"]
    link("someone-else", "another-library")
    monkeypatch.setattr(connector, "_caller_sub", lambda: "someone-else")
    monkeypatch.setattr(connector.serving, "is_served", lambda owner: True)
    assert call("reader_view", delete=path)["status"] == "not_found"
    monkeypatch.setattr(connector, "_caller_sub", lambda: SUB)
    assert call("reader_view", delete=path)["status"] == "deleted"
    assert svc.client.get(path).status_code == 404


def test_a_page_needs_a_library(svc, signed_in):
    assert call("reader_view", atom_ids=["x:1"])["status"] == "no_library"
    assert call("reader_views")["status"] == "no_library"


def test_the_phone_lists_the_pages_its_library_made_from_anywhere(svc, signed_in, monkeypatch):
    """A page made from the Mac (`POST /v1/pages` under the owner token) and one made here are
    one list, and it counts no read."""
    monkeypatch.setenv(connector.BASE_URL_ENV, "https://api.test")
    link(SUB, svc.owner)
    from_mac = svc.client.post("/v1/pages", headers=svc.owner_hdr, json={
        "title": "From the Mac", "items": [{"atom_id": "x:9", "source_type": "x",
                                            "source_url": "https://x.com/a/status/9",
                                            "raw": "hi", "payload": {}}]}).json()
    here = call("reader_view", atom_ids=["x:1"], title="From the phone")["url"]
    before = reads(svc.owner)
    got = call("reader_views")
    assert got["status"] == "listed"
    assert [p["url"] for p in got["pages"]] == [here, "https://api.test" + from_mac["path"]]
    assert reads(svc.owner) == before


def test_a_page_shows_a_long_item_whole_not_one_open_page(svc, signed_in, monkeypatch):
    """`open` answers in 40,000-character parts; a reader-view page is a document, so it carries
    the item's whole text."""
    monkeypatch.setenv(connector.BASE_URL_ENV, "https://api.test")
    monkeypatch.setattr(answer_size, "TEXT_PART", 20)
    link(SUB, svc.owner)
    whole = reading.reads.kb_open("substack:post1", kb=svc.owner, offset=None)["raw"]
    assert len(whole) > 20, "the fixture item must be longer than one open page"
    url = call("reader_view", atom_ids=["substack:post1"], title="Long")["url"]
    html = svc.client.get(url.removeprefix("https://api.test")).text
    # The words that run across the 20-character cut, which a one-page read would split.
    across = whole[12:]
    assert len(whole) > 20 and across in html, across


# ── share and unshare: invites and reader tokens, on this service ─────────────────────────

def grant_count() -> int:
    conn = db.connect()
    try:
        return conn.execute("SELECT COUNT(*) FROM grant_codes").fetchone()[0]
    finally:
        conn.close()


def reader_labels(owner: str) -> list[str]:
    return sorted(t["label"] for t in tokens.list_tokens(owner) if t["role"] == "reader")


def redeem(answer: dict) -> tuple[str, str]:
    """Redeem a `share` answer's invite, as the reader's own Opyt would: `(owner, token)`."""
    return grants.redeem_grant(invite.parse(answer["invite"], "https://unused").code)[:2]


def test_a_share_preview_mints_nothing_and_says_what_an_invite_gives(svc, signed_in):
    """The fixture's library already has one reader, "a reader"."""
    link(SUB, svc.owner)
    before = grant_count()
    got = call("share", for_whom="Maya")
    assert got["status"] == "preview" and got["items"] > 0 and got["readers"] == 1
    assert f"all {got['items']} items" in got["consent"][0]
    assert grant_count() == before and reads(svc.owner) == 0


def test_a_confirmed_share_is_an_invite_that_redeems_into_a_reader_of_this_library(svc,
                                                                                   signed_in):
    link(SUB, svc.owner)
    got = call("share", confirm=True, for_whom="Maya")
    assert got["status"] == "shared" and "Maya" in got["message"]
    owner, token = redeem(got)
    assert owner == svc.owner
    assert tokens.resolve_token(token)["label"] == "Maya"


def test_unshare_cuts_off_the_named_reader_only(svc, signed_in):
    link(SUB, svc.owner)
    redeem(call("share", confirm=True, for_whom="Maya"))
    _, ben = redeem(call("share", confirm=True, for_whom="Ben"))
    preview = call("unshare", reader="maya")
    assert preview["status"] == "preview" and preview["readers_remaining"] == 2
    assert reader_labels(svc.owner) == ["Ben", "Maya", "a reader"], "a preview revokes nothing"

    got = call("unshare", reader="Maya", confirm=True)
    assert got["status"] == "reader_revoked" and got["readers_remaining"] == 2
    assert reader_labels(svc.owner) == ["Ben", "a reader"]
    assert tokens.resolve_token(ben) is not None
    assert call("unshare", reader="Maya", confirm=True)["status"] == "no_such_reader"


def test_unshare_refuses_a_name_two_readers_share(svc, signed_in):
    link(SUB, svc.owner)
    for _ in range(2):
        redeem(call("share", confirm=True, for_whom="Sam"))
    got = call("unshare", reader="Sam", confirm=True)
    assert got["status"] == "ambiguous_reader" and len(got["readers"]) == 2
    assert reader_labels(svc.owner) == ["Sam", "Sam", "a reader"]


def handed_out(owner: str) -> list[tuple[str, str]]:
    """Every key but the owner's, as `(role, label)`."""
    return sorted((t["role"], t["label"]) for t in tokens.list_tokens(owner)
                  if t["role"] != "owner")


def test_an_agent_share_preview_mints_nothing_and_says_what_an_agent_may_do(svc, signed_in):
    link(SUB, svc.owner)
    before = grant_count()
    got = call("share", for_whom="Instinct", to="agent")
    said = " ".join(got["consent"])
    assert got["status"] == "preview" and got["items"] > 0
    for may in ("acts as the user", "save links", "remove items", "add people to follow",
                "invite or cut off readers", "until it is cut off with `unshare`"):
        assert may in said, may
    assert grant_count() == before and reads(svc.owner) == 0
    assert "acts as the user" not in " ".join(call("share", for_whom="Maya")["consent"])


def test_a_confirmed_agent_share_redeems_once_into_an_agent_key_of_this_library(svc, signed_in,
                                                                                monkeypatch):
    monkeypatch.setenv(connector.BASE_URL_ENV, "https://api.test")
    link(SUB, svc.owner)
    got = call("share", confirm=True, for_whom="Instinct", to="agent")
    assert got["status"] == "shared"
    assert "for their agent" in got["message"]
    assert "POST https://api.test/v1/redeem" in got["message"]

    code = invite.parse(got["invite"], "https://unused").code
    redeemed = svc.client.post("/v1/redeem", json={"code": code}).json()
    assert redeemed["role"] == "agent" and redeemed["owner"] == svc.owner
    assert tokens.resolve_token(redeemed["token"])["label"] == "Instinct"
    assert svc.client.post("/v1/redeem", json={"code": code}).status_code == 404
    assert handed_out(svc.owner) == [("agent", "Instinct"), ("reader", "a reader")]


def test_unshare_lists_an_agent_marked_and_cuts_it_off_by_name(svc, signed_in):
    link(SUB, svc.owner)
    _, maya = redeem(call("share", confirm=True, for_whom="Maya"))
    _, agent = redeem(call("share", confirm=True, for_whom="Instinct", to="agent"))

    listed = call("unshare", reader="nobody by this name")
    assert listed["status"] == "no_such_reader"
    assert {r["label"]: r.get("agent", False) for r in listed["readers"]} == {
        "a reader": False, "Maya": False, "Instinct": True}

    preview = call("unshare", reader="instinct")
    assert preview["status"] == "preview" and preview["agent"] is True
    assert preview["readers_remaining"] == 2
    assert "an agent that acts as the user" in preview["consent"][0]
    assert "can no longer search this library or change it" in preview["consent"][1]
    assert tokens.resolve_token(agent) is not None, "a preview revokes nothing"

    got = call("unshare", reader="Instinct", confirm=True)
    assert got["status"] == "reader_revoked" and got["agent"] is True
    assert got["readers_remaining"] == 2 and "change it" in got["message"]
    assert tokens.resolve_token(agent) is None and tokens.resolve_token(maya) is not None
    assert call("unshare", reader="Instinct", confirm=True)["status"] == "no_such_reader"


def test_unshare_refuses_a_name_a_reader_and_an_agent_share(svc, signed_in):
    """An agent that read with a reader's key and is then given an agent's key under the same
    name holds two: the name alone picks neither, and the marked `id` picks the agent's."""
    link(SUB, svc.owner)
    redeem(call("share", confirm=True, for_whom="Instinct"))
    redeem(call("share", confirm=True, for_whom="Instinct", to="agent"))

    got = call("unshare", reader="Instinct", confirm=True)
    assert got["status"] == "ambiguous_reader"
    assert sorted(r.get("agent", False) for r in got["readers"]) == [False, True]
    assert handed_out(svc.owner) == [("agent", "Instinct"), ("reader", "Instinct"),
                                     ("reader", "a reader")]

    agents = next(r["id"] for r in got["readers"] if r.get("agent"))
    assert call("unshare", reader=agents, confirm=True)["status"] == "reader_revoked"
    assert handed_out(svc.owner) == [("reader", "Instinct"), ("reader", "a reader")]


def test_share_and_unshare_touch_only_the_callers_own_library(svc, monkeypatch):
    """Another account's `unshare` cannot see, name or revoke this library's readers, and its
    invites open its own library."""
    link(SUB, svc.owner)
    monkeypatch.setattr(connector, "_caller_sub", lambda: SUB)
    redeem(call("share", confirm=True, for_whom="Maya"))
    other = tokens.mint_token("other", "owner")
    svc.client.post("/v1/upload/other", content=svc.export.read_bytes(),
                    headers={"Authorization": f"Bearer {other}"})
    link("google-other", "other")
    monkeypatch.setattr(connector, "_caller_sub", lambda: "google-other")
    assert call("unshare", reader="Maya", confirm=True)["status"] == "no_such_reader"
    assert redeem(call("share", confirm=True))[0] == "other"
    assert reader_labels(svc.owner) == ["Maya", "a reader"]


def test_share_and_unshare_need_a_library(svc, signed_in):
    for tool, args in (("share", {"confirm": True}), ("unshare", {"reader": "Maya"})):
        assert call(tool, **args)["status"] == "no_library"


# ── the three library writes: left for the Mac, answered with what happened ───────────────

URL = "https://arxiv.org/abs/2401.00001"

# What the local tools answer, in their own shapes, with the lines they write for the Mac's host.
SAVED = {"status": "saved", "kind": "paper", "atom_id": "paper:2401.00001",
         "entry_mode": "user-saved", "reference": URL}
FORGOTTEN = {
    "status": "forgotten", "scope": "atom", "atom_id": "x:1", "description": "x:1 card",
    "who_id": "x:user:1", "when_ts": "2025-01-15", "source_url": "https://example/x:1",
    "references": {"atoms": 1, "chunks": 1, "frontier_candidates": 0}, "snapshot": True,
    "shared": True,
    "consent": ["This removes one atom: x:1 card.",
                "If this X post is still in your bookmarks, it will return on an hourly bookmark "
                "pass. Unbookmark it on x.com to keep it removed.",
                "This install is configured for sharing, so a served copy may contain this atom. "
                "It disappears from that copy after the next successful push with reader demand; "
                "a reader can still receive the previous copy before then."]}
KARPATHY = {"canonical_id": "x:user:9", "name": "Andrej Karpathy", "source": "freeform",
            "was_already_oracle": False, "was_in_roster": False,
            "said": "Andrej Karpathy is new to your library, and is now an Oracle.",
            "handle": "@karpathy"}
ADDED = {
    "confirmed": [KARPATHY], "refused": [], "unresolved": [], "unknown": [], "total_oracles": 1,
    "picks": [{"name": "Andrej Karpathy", "canonical_id": "x:user:9", "newest_posts": False,
               "archives": False, "reach": None, "asked": {"x": None, "web": "all", "papers": "all"},
               "stuck": {"cause": "x_session", "step": "onboard(source='x')"}}],
    "message": "Andrej Karpathy's writing is coming in on its own, and nothing waits on this "
               "conversation. Keep your Mac open and awake while it runs: with the lid closed on "
               "battery it pauses, and picks up again when the Mac wakes. "
               "`oracle(action='progress')` shows where each stands."}
LOCAL = {"hopper": SAVED, "forget": FORGOTTEN, "oracle": ADDED}

WRITES = (("hopper", {"reference": URL}),
          ("forget", {"atom_id": "x:1", "confirm": True}),
          ("oracle", {"action": "confirm", "add_handles": ["@karpathy"], "x_lookback": "1yr"}))

# How a write is done, which no answer or description says: the Mac, the calls left for it, and
# the local tools the web does not have (`onboard`).
HOW = re.compile(r"\bMacs?\b|queue|\bthe line\b|check[- ]in|onboard|worker|background")


def as_the_local_tool(call: dict) -> dict:
    return LOCAL[call["tool"]]


def calls() -> list[dict]:
    conn = db.connect()
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM line_calls ORDER BY asked")]
    finally:
        conn.close()


def until(done, what: str) -> None:
    deadline = time.monotonic() + 5
    while not done():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def texts(value) -> list[str]:
    """Every string in an answer."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in texts(v)]
    if isinstance(value, list):
        return [t for v in value for t in texts(v)]
    return []


def wait_for(monkeypatch, seconds: float) -> None:
    """How long a web call waits for its answer here, in place of 25 seconds."""
    monkeypatch.setitem(line.call.__kwdefaults__, "wait_s", seconds)


@pytest.fixture()
def lib(svc, signed_in, monkeypatch):
    """The signed-in account's library, with the line quickened: the table is read every 20 ms,
    and a web call waits at most 5 seconds for an answer the Mac here gives at once."""
    link(SUB, svc.owner)
    monkeypatch.setattr(line, "POLL_S", 0.02)
    wait_for(monkeypatch, 5)
    return svc


def test_each_write_reaches_the_mac_as_the_local_tools_own_call_and_answers_what_happened(lib):
    with Mac(lib, as_the_local_tool) as mac:
        saved, gone, added = (call(tool, **args) for tool, args in WRITES)

    assert [(c["tool"], c["args"]) for c in mac.taken] == [
        ("hopper", {"reference": URL, "confirm": True}),
        ("forget", {"atom_id": "x:1", "confirm": True}),
        ("oracle", {"action": "confirm", "add_handles": ["@karpathy"], "x_lookback": "1yr"})]
    assert saved == SAVED
    assert gone == {"status": "forgotten", "scope": "atom", "atom_id": "x:1",
                    "description": "x:1 card", "who_id": "x:user:1", "when_ts": "2025-01-15",
                    "source_url": "https://example/x:1", "consent": FORGOTTEN["consent"][:2]}
    assert added == {"status": "ok", "confirmed": [KARPATHY], "refused": [], "unresolved": [],
                     "unknown": [], "total_oracles": 1}
    for answer in (saved, gone, added):
        for text in texts(answer):
            assert not HOW.search(text) and "latest" not in text, text
            assert "computer" not in text and "install" not in text, text


def test_with_nothing_on_the_line_a_write_is_left_for_later_in_one_plain_sentence(lib):
    said = [call(tool, **args) for tool, args in WRITES]
    assert said == [
        {"status": "later", "message": "It'll be in your library when your computer is next on."},
        {"status": "later",
         "message": "It'll be removed from your library when your computer is next on."},
        {"status": "later",      # ruled 2026-12-06: who, and when the Mac was last on
         "message": "@karpathy will be added when your Mac is next on. It has not been on since "
                    "Opyt was linked here."}]
    assert [(c["tool"], c["state"]) for c in calls()] == [
        ("hopper", "waiting"), ("forget", "waiting"), ("oracle", "waiting")]


def test_a_write_taken_and_not_finished_within_the_wait_is_being_done(lib, monkeypatch):
    wait_for(monkeypatch, 0.3)
    with Mac(lib):
        assert call("hopper", reference=URL) == {
            "status": "working", "message": "It's being saved now. `status` says how it ends."}
        assert call("oracle", action="confirm", add_handles=["@karpathy"])["status"] == \
            "working"
    assert [c["state"] for c in calls()] == ["running", "running"]


def test_a_call_the_mac_could_not_run_fails_with_its_reason_or_the_tools_own_sentence(lib):
    with Mac(lib, lambda c: {"message": "That link cannot be read."}, ok=False):
        assert call("hopper", reference=URL) == {"status": "failed",
                                                 "message": "That link cannot be read."}
    with Mac(lib, lambda c: {}, ok=False):
        assert call("forget", atom_id="x:1", confirm=True) == {
            "status": "failed", "message": "It could not be removed."}


def test_an_outcome_that_came_late_is_told_once_on_the_next_answer_of_any_tool(lib):
    assert call("hopper", reference=URL)["status"] == "later"
    assert "earlier" not in call("search", query="autonomous"), "nothing has ended yet"

    with Mac(lib, as_the_local_tool):
        until(lambda: calls()[0]["state"] == "done", "the Mac never saved the link")

    found = call("search", query="autonomous")
    assert found["earlier"] == [f"{URL} is saved in the library."] and found["hits"]
    assert "earlier" not in call("search", query="autonomous")
    assert "earlier" not in call("status")
    (change,) = call("status")["changes"]
    assert (change["tool"], change["args"], change["answer"]) == (
        "hopper", {"reference": URL}, SAVED)
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", change["asked"])


def test_a_watch_call_left_from_before_its_retirement_is_never_told_or_shown(lib):
    """A `watch` call asked before 2026-12-06 may still sit on the line, answered late. Nothing
    is said of it, and the answers it rides on are not broken by it."""
    conn = db.connect()
    conn.execute("INSERT INTO line_calls (id, owner, tool, args, state, answer, asked, "
                 "waited_until, told) VALUES ('old', ?, 'watch', ?, 'done', ?, 1, 2, 0)",
                 (lib.owner, '{"action": "create", "name": "Boltz-2"}',
                  '{"status": "ok", "name": "Boltz-2"}'))
    conn.commit()
    conn.close()

    assert "earlier" not in call("search", query="autonomous")
    assert call("status")["changes"] == []


def test_another_account_never_sees_or_is_handed_this_librarys_calls(svc, monkeypatch):
    other = SimpleNamespace(owner="other", owner_hdr={
        "Authorization": f"Bearer {tokens.mint_token('other', 'owner')}"})
    svc.client.post("/v1/upload/other", content=svc.export.read_bytes(), headers=other.owner_hdr)
    link(SUB, svc.owner)
    link("google-other", "other")
    monkeypatch.setattr(line, "POLL_S", 0.02)

    monkeypatch.setattr(connector, "_caller_sub", lambda: SUB)
    assert call("hopper", reference=URL)["status"] == "later"

    monkeypatch.setattr(connector, "_caller_sub", lambda: "google-other")
    with Mac(other, as_the_local_tool) as theirs:
        assert call("status")["changes"] == []
        time.sleep(0.3)
    assert theirs.taken == [], "another library's Mac is never handed the call"

    with Mac(svc, as_the_local_tool):
        until(lambda: calls()[0]["state"] == "done", "the Mac never saved the link")
    assert "earlier" not in call("search", query="autonomous"), "nor told how it ended"
    assert call("status")["changes"] == []
    monkeypatch.setattr(connector, "_caller_sub", lambda: SUB)
    assert call("search", query="autonomous")["earlier"] == [f"{URL} is saved in the library."]


def test_forget_previews_from_the_served_copy_and_leaves_no_call(lib):
    """The consent is the local tool's own: a saved X post can come back from the bookmarks. The
    sentences about the install's sharing and about what only the Mac holds are not in it."""
    one = call("forget", atom_id="x:1")
    assert one["status"] == "preview"
    assert one["atoms"] == [{"atom_id": "x:1", "description": "x:1 card", "who_id": "x:user:1",
                             "when_ts": "2025-01-15", "source_url": "https://example/x:1"}]
    assert one["consent"][0] == "This removes one atom: x:1 card."
    assert any("bookmarks" in s for s in one["consent"])

    several = call("forget", atom_ids=["x:1", "blog:home", "x:1"])
    assert [a["atom_id"] for a in several["atoms"]] == ["x:1", "blog:home"]
    assert several["consent"][0] == "This removes these 2 atoms."

    missing = call("forget", atom_ids=["x:1", "nope:1"])
    assert missing["status"] == "not_found" and missing["unknown"] == ["nope:1"]

    oracle = call("forget", oracle="@alice")
    assert oracle == {
        "status": "preview", "scope": "oracle", "canonical_id": "x:user:1", "name": "Alice",
        "atoms_kept": 1,
        "consent": ["This stops tracking one Oracle: Alice (x:user:1).",
                    "Their 1 existing atoms, identity records and trust roots remain.",
                    "Future scheduled refreshes will not select this person. Removal takes "
                    "effect at once: whatever a running refresh brings in after it is not kept. "
                    "Bookmarks and separately saved links can still arrive.",
                    "Adding this Oracle again starts a new subscription."]}
    assert call("forget", oracle="nobody we follow")["status"] == "not_found"

    for answer in (one, several, missing, oracle):
        for text in texts(answer):
            assert not HOW.search(text), text
            assert not re.search(r"install|served copy|delete_atoms|registrations", text), text
    assert calls() == [] and reads(lib.owner) == 0


@pytest.mark.parametrize("args", [{}, {"atom_id": "x:1", "oracle": "@alice"},
                                  {"atom_ids": []}, {"oracle": "  "},
                                  {"atom_id": "x:1", "atom_ids": ["x:2"]}])
def test_forget_names_exactly_one_thing_or_nothing_is_asked(lib, args):
    got = call("forget", confirm=True, **args)
    assert got == {"status": "error",
                   "message": "Give exactly one of atom_id, atom_ids or oracle."}
    assert calls() == []


def test_oracle_offers_six_actions_and_asks_nothing_for_any_other(lib):
    got = call("oracle", action="review")
    assert got["status"] == "error"
    assert "screen, candidates, confirm, ingest, progress, map" in got["reason"]
    assert calls() == []

    async def inputs():
        async with Client(connector.build()) as client:
            tool = next(t for t in await client.list_tools() if t.name == "oracle")
            return tool.model_dump(by_alias=True)["inputSchema"]
    assert set(asyncio.run(inputs())["properties"]) == mac_line.ALLOWED["oracle"]


@pytest.mark.parametrize("action", ["screen", "candidates", "progress", "map"])
def test_a_list_of_people_cannot_be_shown_with_nothing_on_the_line_and_no_call_is_left(lib,
                                                                                      action):
    got = call("oracle", action=action)
    assert got == {"status": "unavailable",
                   "message": library_writes._ORACLE_SHOWING.unavailable}
    assert calls() == []


def test_a_web_confirm_adds_the_person_on_the_mac_and_answers_with_their_name(lib, monkeypatch):
    """Both ends for real: the connector's call goes over the line to the Mac's own `oracle`
    tool, run by the line job's `outcome` on a store of the Mac's, and the web answers with who
    was added."""
    monkeypatch.setattr("pipeline.worker.job_queue.request_now", lambda *a, **k: True)
    monkeypatch.setattr(liveness, "repair_or_report_cached", lambda **kw: {"ok": True})
    monkeypatch.setattr(connections, "_connected_x", lambda: False)
    with closing(schema.connect()) as conn:
        schema.upsert_entity(conn, "x:user:5", name="Carol Ada", profile={"handle": "carol"})

    with Mac(lib, lambda c: mac_line.outcome(c["tool"], c["args"])[1]) as mac:
        got = call("oracle", action="confirm", add_handles=["@carol"])

    assert [c["args"] for c in mac.taken] == [{"action": "confirm", "add_handles": ["@carol"]}]
    assert got["status"] == "ok" and got["confirmed"][0]["name"] == "Carol Ada"
    assert got["confirmed"][0]["said"].startswith("Carol Ada was already in your roster")
    assert "picks" not in got and "message" not in got
    with closing(schema.connect()) as conn:
        assert roster.on_roster(conn, "x:user:5")


def test_a_mac_on_the_previous_release_is_answered_with_update_opyt(lib, monkeypatch):
    """A Mac whose release has no `oracle` in its allow-list refuses the call with its own
    sentence; the web tells the user to update Opyt on their Mac instead."""
    before = {k: v for k, v in mac_line.ALLOWED.items() if k != "oracle"}
    before["add_oracle"] = frozenset({"reference", "confirm"})
    monkeypatch.setattr(mac_line, "ALLOWED", before)

    def previous_release(c):
        ok, answer = mac_line.outcome(c["tool"], c["args"])
        assert ok is False
        return answer

    with Mac(lib, previous_release, ok=False):
        confirmed = call("oracle", action="confirm", add_handles=["@carol"])
        screened = call("oracle", action="screen")
    for got in (confirmed, screened):
        assert got["status"] == "failed"
        assert "Update Opyt on your Mac" in got["message"]


def test_the_library_writes_need_a_library(svc, signed_in):
    for tool, args in WRITES:
        assert call(tool, **args)["status"] == "no_library"
    assert calls() == []


def test_status_lists_no_changes_when_none_were_asked(lib):
    assert call("status")["changes"] == []


def test_a_failure_to_tell_an_earlier_outcome_never_breaks_a_tool_call(lib, monkeypatch):
    def broken(owner):
        raise RuntimeError("an answer this version cannot read")
    monkeypatch.setattr(library_writes, "earlier", broken)
    assert call("search", query="autonomous")["hits"]


def test_nothing_the_writes_say_tells_how_they_are_done():
    """Results, not plumbing: no description and no fixed sentence names the Mac, the calls left
    for it, or a tool the web does not have. The one mention of the computer is the sentence for a
    write that waits for it. A change to the user's people that waits names the Mac and is made
    per call (ruled 2026-12-06), so it is no fixed sentence."""
    async def listed():
        async with Client(connector.build()) as client:
            return await client.list_tools()
    described = {t.name: t.description for t in asyncio.run(listed())
                 if t.name in dict(WRITES)}
    assert set(described) == set(dict(WRITES))
    showing = (library_writes._ORACLE_SHOWING,)
    said = [s for kind in (*library_writes._WORDING.values(), *showing)
            for s in (kind.working, kind.later, kind.failed, kind.unavailable)
            if isinstance(s, str)]
    fixed = [*said, library_writes._UPDATE]
    for text in (*described.values(), connector._INSTRUCTIONS, *fixed):
        if text not in (described.get("oracle"), library_writes._UPDATE):
            assert not HOW.search(text), HOW.search(text)
    for text in (*described.values(), connector._INSTRUCTIONS):
        assert "computer" not in text, text
    with_computer = [s for s in fixed if "computer" in s]
    # A read of the user's people runs only while it is on, like `mac_reads.NOT_ON_LINE`.
    on = library_writes._ORACLE_SHOWING.unavailable
    assert with_computer == [*(kind.later for kind in library_writes._WORDING.values()
                               if isinstance(kind.later, str)), on]
    assert all(s.endswith("when your computer is next on.") for s in with_computer[:-1])


# ── a library someone shared with the caller ──────────────────────────────────────
#
# The friend has no Opyt and no library: they sign in to the connector with their own Google
# account and paste the invite. Everything they read is the owner's served copy.

FRIEND = "google-friend"


@pytest.fixture()
def friend(monkeypatch):
    monkeypatch.setattr(connector, "_caller_sub", lambda: FRIEND)


def invite_for(svc, *, label: str = "Leo", agent: bool = False, hdr: dict | None = None) -> str:
    """An invite link the way an owner gets one, for `svc`'s library or the one `hdr` owns."""
    code = svc.client.post("/v1/grant", json={"label": label, "agent": agent},
                           headers=hdr or svc.owner_hdr).json()["code"]
    return invite.link(code)


def test_an_account_with_no_library_accepts_an_invite_and_reads_it(svc, friend):
    got = call("accept", invite=invite_for(svc))
    assert (got["status"], got["kb"], got["from"]) == ("accepted", LABEL, LABEL)
    # Where a library of their own comes from is said with the acceptance.
    assert connector.SETUP_URL in got["message"]

    found = call("search", query="autonomous", kb=LABEL)
    hits = found["hits"]
    # A page holds only the user's own items, so a shared library's answers do not offer one.
    assert "readable" not in found
    assert hits and all(h["kb"] == LABEL for h in hits)
    assert call("open", atom_id=hits[0]["atom_id"], kb=LABEL)["raw"]
    assert call("search", count=True, kb=LABEL)["total"]
    assert call("search", date_from="2000-01-01", kb=LABEL)["hits"]
    # One library to read and none of their own: they need not name it.
    assert call("search", query="autonomous")["hits"]
    # Counted, and the owner sees this reader under the name they invited.
    assert reads(svc.owner) == 5
    assert "Leo" in [t["label"] for t in tokens.list_tokens(svc.owner)]


def test_a_shared_library_is_read_and_nothing_else(svc, friend):
    call("accept", invite=invite_for(svc))
    for tool, args in (("hopper", {"reference": "https://example.com/a"}), ("share", {}),
                       ("reader_view", {"atom_ids": ["x:1"]}), ("status", {})):
        got = call(tool, **args)
        assert got["status"] == "no_library" and got["shared_with_you"] == [LABEL], tool
        assert connector.SETUP_URL in got["message"]


def test_the_owner_cutting_a_reader_off_ends_their_reads_here(svc, friend):
    call("accept", invite=invite_for(svc))
    held = next(t for t in tokens.list_tokens(svc.owner) if t["label"] == "Leo")
    tokens.revoke(svc.owner, held["token_sha256"])
    assert call("search", query="autonomous", kb=LABEL)["status"] == "access_ended"
    # Said once: nothing is kept about a share that has ended.
    assert call("search", query="autonomous", kb=LABEL)["status"] == "no_such_library"
    assert call("search", query="autonomous")["status"] == "no_library"


def test_an_agent_invite_is_refused_and_left_for_the_agent(svc, friend):
    link_ = invite_for(svc, agent=True)
    assert call("accept", invite=link_)["status"] == "agent_invite"
    redeemed = svc.client.post("/v1/redeem", json={"code": link_.rsplit("#", 1)[1]})
    assert redeemed.json()["role"] == "agent"


def test_a_used_invite_and_a_paste_with_no_code_say_so(svc, friend):
    link_ = invite_for(svc)
    assert call("accept", invite=link_)["status"] == "accepted"
    assert call("accept", invite=link_)["status"] == "code_unavailable"
    assert call("accept", invite="here you go")["status"] == "not_an_invite"


def test_an_account_reads_its_own_library_unless_kb_names_a_shared_one(svc, signed_in):
    mine = tokens.mint_token("mine", "owner", label="Mine")
    svc.client.post("/v1/upload/mine", content=svc.export.read_bytes(),
                    headers={"Authorization": f"Bearer {mine}"})
    link(SUB, "mine")
    call("accept", invite=invite_for(svc))
    assert all(h["kb"] == "mine" for h in call("search", query="autonomous")["hits"])
    assert all(h["kb"] == LABEL for h in call("search", query="autonomous", kb=LABEL)["hits"])
    assert call("status")["shared_with_you"] == [LABEL]
    assert call("search", query="autonomous", kb="nobody")["status"] == "no_such_library"


def test_two_libraries_of_one_name_are_told_apart_and_a_second_invite_keeps_the_name(svc, friend):
    other = tokens.mint_token("other", "owner", label=LABEL)
    other_hdr = {"Authorization": f"Bearer {other}"}
    assert call("accept", invite=invite_for(svc))["kb"] == LABEL
    second = call("accept", invite=invite_for(svc, hdr=other_hdr))
    assert (second["kb"], second["renamed_from"]) == (f"{LABEL}-2", LABEL)
    again = call("accept", invite=invite_for(svc, label="Leo again"))
    assert again["kb"] == LABEL and "renamed_from" not in again



# ── what only the desktop app does, and who an invite is for ──────────────────────

def test_the_connector_says_what_only_the_desktop_app_does(svc, signed_in):
    """One sentence, the same the user hears when they connect: in the server's instructions,
    and in `status`'s description for a client that shows a model only the tools."""
    async def listed():
        async with Client(connector.build()) as client:
            return await client.list_tools()
    described = {t.name: t.description for t in asyncio.run(listed())}
    assert desktop_only.SENTENCE in connector._INSTRUCTIONS
    assert desktop_only.SENTENCE in described["status"]


def test_share_takes_who_it_is_for_and_refuses_another_word(svc, signed_in):
    link(SUB, svc.owner)
    assert call("share", to="agent")["consent"] == list(agent_invite.CONSENT)
    assert call("share", confirm=True, to="connector")["status"] == "error"


# ── the reads only the Mac can make: `look`, `open` of an X post, a page of new saves ──────

POST = "https://x.com/lab/status/1750000000000000000"
LOOKED = {"status": "ok", "days": 7, "searched": ['from:lab since:2026-11-28'],
          "names": [{"name": "from:lab", "by_source": {"x": 1}, "results": {"x": [
              {"title": "Lab (@lab)", "when": "2026-12-01", "cite": f"[Lab]({POST})",
               "snippet": "what we found", "save": {"reference": POST, "confirm": True}}]}}],
          "next": "These were found just now ..."}
READ = {"atom_id": POST, "stored": False, "source_type": "x", "raw": "# The Lab\n\nwhat we found"}
MADE = {"status": "made", "url": "https://api.test/p/abc", "message": "made"}


def the_mac_reads(call: dict) -> dict:
    return {"look": LOOKED, "open": READ, "reader_view": MADE}[call["tool"]]


def test_a_look_runs_on_the_mac_and_its_saves_are_ones_the_webs_hopper_takes(lib):
    with Mac(lib, the_mac_reads) as mac:
        got = call("look", x_search="from:lab")
    assert [(c["tool"], c["args"]) for c in mac.taken] == [("look", {"x_search": "from:lab"})]
    assert got["searched"] == LOOKED["searched"]
    [result] = got["names"][0]["results"]["x"]
    assert result["save"] == {"reference": POST}          # `confirm` is not a hopper argument here


def test_with_no_mac_on_the_line_a_read_is_refused_in_one_sentence_and_nothing_is_left(lib):
    assert call("look", names=["Boltz-2"]) == {"status": "unavailable",
                                               "message": mac_reads.NOT_ON_LINE}
    assert call("open", atom_id=POST) == {"status": "unavailable",
                                          "message": mac_reads.NOT_ON_LINE}
    assert calls() == []


def test_an_x_post_the_copy_lacks_is_read_on_the_mac_and_one_it_holds_from_the_copy(lib):
    with Mac(lib, the_mac_reads) as mac:
        assert call("open", atom_id=POST) == READ
        held = call("open", atom_id="https://x.com/someone/status/1")    # the copy's `x:1`
        missing = call("open", atom_id="nope:1")
    assert [(c["tool"], c["args"]) for c in mac.taken] == [("open", {"atom_id": POST})]
    assert held["atom_id"] == "x:1" and missing["error"] == "not found"


def test_a_page_of_items_the_copy_lacks_is_made_on_the_mac_and_otherwise_from_the_copy(
        lib, monkeypatch):
    monkeypatch.setenv(connector.BASE_URL_ENV, "https://api.test")
    ids = ["x:1", "x:1750000000000000000"]                 # the second saved a moment ago
    # With no Mac on the line the copy makes what it can, and says what it lacks.
    got = call("reader_view", atom_ids=ids, title="Findings")
    assert got["status"] == "made" and got["missing"] == ["x:1750000000000000000"]
    with Mac(lib, the_mac_reads) as mac:
        assert call("reader_view", atom_ids=ids, title="Findings") == MADE
        from_copy = call("reader_view", atom_ids=["x:1"], title="Findings")
    assert [(c["tool"], c["args"]) for c in mac.taken] == [("reader_view", {"atom_ids": ids})]
    assert from_copy["status"] == "made" and from_copy["url"].startswith("https://api.test/p/")


def test_a_page_made_on_an_a13_mac_for_the_web_still_carries_the_hosts_title_and_answer(
        lib, monkeypatch):
    """docs/plans/2026-12-07-reader-view-title-and-summary-back.md: a Mac on 0.1.0a13 runs a web
    reader view only with `atom_ids` (its line refuses the rest) and posts the page with items
    alone, so the box names the page the Mac made."""
    monkeypatch.setenv(connector.BASE_URL_ENV, "https://api.test")
    ids = ["x:1", "x:1750000000000000000"]                 # the second saved a moment ago

    def a13(call: dict) -> dict:
        if refused := mac_line.refusal(call["tool"], call["args"]):
            return {"status": "failed", "message": refused}
        made = lib.client.post("/v1/pages", headers=lib.owner_hdr, json={"items": [
            {"atom_id": "x:9", "source_type": "x", "source_url": "https://x.com/a/status/9",
             "raw": "hi", "payload": {}}]}).json()
        return {"status": "made", "url": "https://api.test" + made["path"], "message": "made"}

    with Mac(lib, a13):
        got = call("reader_view", atom_ids=ids, title="Findings", note="What was asked",
                   answer="Rollups got **cheap**.")
    assert got["status"] == "made"
    html = lib.client.get(got["url"].removeprefix("https://api.test")).text
    assert "<h1>Findings</h1>" in html and "What was asked" in html
    assert "<strong>cheap</strong>" in html


def test_a_read_that_answers_late_is_never_told_and_status_still_answers(lib, monkeypatch):
    monkeypatch.setattr(mac_reads, "WAIT_S", 0.3)
    with Mac(lib) as mac:
        assert call("look", names=["Boltz-2"]) == {"status": "unfinished",
                                                   "message": mac_reads.STILL_WORKING}
        lib.client.post(f"/v1/line/{mac.taken[0]['id']}/answer", headers=lib.owner_hdr,
                        json={"ok": True, "answer": LOOKED})
    got = call("status")
    assert "earlier" not in got and got["changes"] == []
