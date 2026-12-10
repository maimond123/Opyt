"""
service/mac_reads.py — the read-only calls the web runs on the owner's Mac, because only the Mac
can make them: `look` (searching X needs the Mac's X session), `open` of an X post the served copy
lacks (read from X the same way), and `reader_view` of items the served copy has not caught up
with, such as posts saved from the phone a moment ago.

Each asks the Mac over the line (`line.call`) and hands back the Mac's own answer. None of them
changes the library, and none is worth doing once its asker has gone, so a call is never left for
later (`later=False`): with no Mac on the line it is refused in one sentence.
"""
from __future__ import annotations

from pipeline.retrieval import peers
from service import line, owner_tools

# The longest the web waits for the Mac's answer: `look`'s own 40-second budget
# (`look.BUDGET_S`), plus the Mac picking the call up and the answer's way back.
WAIT_S = 55.0

# Said as `library_writes` says it: the user's computer, never how the call reaches it.
NOT_ON_LINE = ("This runs on your computer, which isn't on right now. Try again once it's "
               "awake with Opyt running.")
# Said when the Mac took a read and had not answered within the wait. Its answer, when it comes,
# is not kept or told later: a read has nothing to do once its asker has gone.
STILL_WORKING = ("Your computer didn't finish this in time, and its answer won't come back here. "
                 "Ask again to run it again.")


async def look(owner: str, *, names: list | None, x_search: str | None,
               sources: list[str] | None, days: int | None) -> dict:
    """The Mac's `look`, with each result's `save` as the web's `hopper` takes it."""
    got = await _ask(owner, "look", {"names": names, "x_search": x_search, "sources": sources,
                                     "days": days})
    return web_saves(got)


async def open_post(owner: str, atom_id: str) -> dict:
    """The Mac's `open` of an X post's link: the post and its author's thread, read from X."""
    return await _ask(owner, "open", {"atom_id": atom_id})


async def reader_view(owner: str, reader: str, atom_ids: list[str] | None, title: str | None,
                      note: str | None, answer: str | None) -> dict:
    """A reader view of `atom_ids`: made by the Mac when the served copy lacks some of them and
    the Mac is on the line, since a save reaches the copy only a minute or two after it lands;
    otherwise from the served copy (`owner_tools.reader_view`).

    The Mac is sent only `atom_ids`, which every release takes (a Mac on 0.1.0a13 refuses a title,
    note or answer), and the page it made is given the host's words here, on the box that keeps
    it."""
    ids = atom_ids or []
    if ids and line.held(owner) and lacks(owner, ids):
        got = await _ask(owner, "reader_view", {"atom_ids": ids})
        if got.get("status") == "made" and (title or note or answer):
            owner_tools.name_page(owner, got["url"], title, note, answer)
        return got
    return owner_tools.reader_view(owner, reader, ids, title, note, answer, None)


def lacks(owner: str, atom_ids: list[str]) -> list[str]:
    """The ids `owner`'s served copy does not hold. A check before a page is made, not a read of
    an item, so it is not counted."""
    conn, _label = peers.open_peer(owner)
    try:
        return [i for i in dict.fromkeys(atom_ids)
                if conn.execute("SELECT 1 FROM atoms WHERE atom_id = ?", (i,)).fetchone() is None]
    finally:
        conn.close()


async def _ask(owner: str, tool: str, args: dict) -> dict:
    args = {k: v for k, v in args.items() if v is not None}
    return answered(await line.call(owner, tool, args, wait_s=WAIT_S, later=False))


# ── deciding ─────────────────────────────────────────────────────────────────────

def answered(result: line.Result) -> dict:
    """What the web says of a read, by how its call stands:

      done      the Mac's own answer
      failed    `{status: "failed", message}`: the Mac's reason
      running   `{status: "unfinished", message}`: the Mac took it and had not answered in
                time; its answer is never told
      waiting   `{status: "unavailable", message}`: no Mac on the line, or none took it"""
    if result.state == line.DONE:
        return result.answer
    if result.state == line.FAILED:
        return {"status": "failed",
                "message": (result.answer or {}).get("message") or "It could not be done."}
    if result.state == line.RUNNING:
        return {"status": "unfinished", "message": STILL_WORKING}
    return {"status": "unavailable", "message": NOT_ON_LINE}


def web_saves(answer: dict) -> dict:
    """`look`'s answer as the web gives it: each result's `save` without `confirm`, which the
    web's `hopper` does not take, since it saves in one step."""
    for entry in answer.get("names") or []:
        for results in (entry.get("results") or {}).values():
            for result in results:
                if isinstance(result.get("save"), dict):
                    result["save"] = {k: v for k, v in result["save"].items() if k != "confirm"}
    return answer
