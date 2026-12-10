"""
service/library_writes.py — the three tools that change the library, as the web offers them: save
a link (`hopper`), `forget` and choose people (`oracle`).

The library lives on the owner's Mac, so nothing here writes it. Each flow builds the arguments
of the local tool's own call, asks the Mac to run it (`line.call`), and gives the answer back.
The connector's tools are thin entries to these flows, and nothing a local tool does is done a
second time here.

An answer says what happened and never how (`answered`): the Mac's own answer when it came within
the wait, without the parts written for the Mac's own host; otherwise one sentence, that it is
being done or that it will be. A change to the user's people that waits for the Mac names who and
when the Mac was last on (David, 2026-12-06): "Gavin Baker will be added when your Mac is next
on. It was last on 3 hours ago." (`_people_queued`). A Mac on a release that does not run the
tool from the web is told to update (`_UPDATE`). An outcome that came after its call stopped
waiting is told once, as a line on the next answer of any tool (`earlier`), and `status` shows the
latest (`recent`).

Where the host can check for itself, the web skips the local preview: a link is saved in one
step. A person is added by `oracle`'s confirm, as on the Mac. `forget` keeps its preview, built
from the served copy with no call: an Oracle by the local preview itself, which runs on the copy,
and items from their rows there with the local consent sentences, because the local item preview
reads tables the copy does not carry.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import NamedTuple

from pipeline.forget import atoms as removal
from pipeline.forget import oracle as forget_oracle
from pipeline.oracles import roster
from pipeline.oracles import told
from pipeline.retrieval import peers
from service import line

ORACLE_ACTIONS = ("screen", "candidates", "confirm", "ingest", "progress", "map", "merge",
                  "decline")
# The ones that change the library; the rest are reads with nothing to do once their asker has
# gone.
_ORACLE_WRITES = ("confirm", "ingest", "merge", "decline")
# How long the web waits for an `oracle` read: `progress` itself waits up to ~40 seconds for a
# milestone to move (`progress.PROGRESS_WAIT_SECONDS`), plus the Mac picking the call up and the
# answer's way back.
_ORACLE_READ_WAIT_S = 55.0


# ── the flows ────────────────────────────────────────────────────────────────────

async def hopper(owner: str, reference: str, kind_hint: str | None = None) -> dict:
    """Save one link into `owner`'s library: the local `hopper`, confirmed. The host has read
    the link itself, so there is no preview; an x.com link is saved as given."""
    return await _asked(owner, "hopper", {"reference": reference, "kind_hint": kind_hint,
                                          "confirm": True})


async def forget(owner: str, *, atom_id: str | None = None, atom_ids: list[str] | None = None,
                 oracle: str | None = None, confirm: bool = False) -> dict:
    """Remove items from `owner`'s library, or stop following one Oracle. Without `confirm`, a
    preview from the served copy, with no call; with it, the local `forget`, confirmed."""
    target = _target(atom_id, atom_ids, oracle)
    if target is None:
        return {"status": "error",
                "message": "Give exactly one of atom_id, atom_ids or oracle."}
    if not confirm:
        return _preview(owner, target)
    return await _asked(owner, "forget", {**target, "confirm": True})


async def oracle(owner: str, action: str, *, canonical_ids: list[str] | None = None,
                 add_handles: list[str] | None = None, top_n: int | None = None,
                 limit: int | None = None, source: str | None = None,
                 x_lookback: str | None = None, web_lookback: str | None = None,
                 scholar_lookback: str | None = None, scholar_topics: list[str] | None = None,
                 query: str | None = None, min_signals: int | None = None,
                 oracle: str | None = None) -> dict:
    """One action of the local `oracle` on `owner`'s people: the one way to add a person, as on
    the Mac. `confirm`, `ingest`, `merge` and `decline` change the library and are kept for the
    Mac's next turn on the line; the reads are not, and wait long enough for `progress` to answer."""
    if action not in ORACLE_ACTIONS:
        return {"status": "error",
                "reason": f"action is one of {', '.join(ORACLE_ACTIONS)} (got {action!r})."}
    writes = action in _ORACLE_WRITES
    return await _asked(owner, "oracle", {
        "action": action, "canonical_ids": canonical_ids, "add_handles": add_handles,
        "top_n": top_n, "limit": limit, "source": source, "x_lookback": x_lookback,
        "web_lookback": web_lookback, "scholar_lookback": scholar_lookback,
        "scholar_topics": scholar_topics, "query": query, "min_signals": min_signals,
        "oracle": oracle}, later=writes, **({} if writes else {"wait_s": _ORACLE_READ_WAIT_S}))


async def _asked(owner: str, tool: str, args: dict, *, later: bool = True,
                 wait_s: float | None = None) -> dict:
    """Ask the Mac for one call of `tool`, and give the web's answer for how it stands. A call
    left for the Mac is answered with what the web knows of it (`_away`)."""
    args = {k: v for k, v in args.items() if v is not None}
    wait = {} if wait_s is None else {"wait_s": wait_s}
    result = await line.call(owner, tool, args, later=later, **wait)
    return answered(tool, args, result,
                    _away(owner, args) if result.state == line.WAITING else None)


class Away(NamedTuple):
    """What the web knows of a Mac that is not on the line, for the answer to a call left for
    it: when it was last on (unix seconds, None if never), the time now, and the names the served
    copy gives the call's canonical_ids."""
    seen: float | None
    now: float
    names: dict[str, str]


def _away(owner: str, args: dict) -> Away:
    return Away(line.last_seen(owner), time.time(), _names(owner, args.get("canonical_ids")))


def _names(owner: str, ids: list[str] | None) -> dict[str, str]:
    """`{canonical_id: name}` from `owner`'s served copy. A library with no copy yet names
    nobody, and the answer falls back to the ids: it is never refused for a name."""
    if not ids:
        return {}
    try:
        conn, _label = peers.open_peer(owner)
    except peers.PeerUnavailable:
        return {}
    try:
        return {cid: name for cid in ids if (name := roster.name_for(conn, cid))}
    finally:
        conn.close()


# ── what the web answers ─────────────────────────────────────────────────────────

def answered(tool: str, args: dict, result: line.Result, away: Away | None = None) -> dict:
    """What the web says of a call, by how it stands:

      done      the Mac's answer, as this tool gives it here (`_Wording.done`)
      failed    `{status: "failed", message}`: the Mac's reason, else the tool's own sentence;
                to update Opyt when the Mac's release does not run the tool from the web
      running   `{status: "working", message}`: it is being done now
      waiting   `{status: "later", message}`: it will be done, said with `away` when the call
                was just left (`_Wording.later`); `unavailable` for a call with nothing to do
                later"""
    said = _wording(tool, args)
    if result.state == line.DONE:
        return said.done(result.answer)
    if result.state == line.FAILED:
        why = result.answer.get("message")
        return {"status": "failed",
                "message": _UPDATE if why == _not_run(tool) else why or said.failed}
    if result.state == line.RUNNING:
        return {"status": "working", "message": said.working}
    if said.later is None:
        return {"status": "unavailable", "message": said.unavailable}
    later = said.later if isinstance(said.later, str) else said.later(args, away)
    return {"status": "later", "message": later}


def _not_run(tool: str) -> str:
    """The Mac's refusal of a tool its release does not run from the web, word for word as every
    release since the line says it (`mcp_server/line.py`, `refusal`). The service offers a tool
    before every Mac has the release that runs it, so this is met while Macs catch up."""
    return f"Opyt does not run {tool!r} from the web."


_UPDATE = ("Opyt on your Mac is too old to do this from here. Update Opyt on your Mac, then try "
           "again.")


def earlier(owner: str) -> list[str]:
    """One line for each of `owner`'s calls that ended after its asker stopped waiting. Each is
    given once: the next answer of any tool carries it."""
    return [_wording(c["tool"], c["args"]).line(c["args"], _answer(c))
            for c in line.untold(owner) if _changes(c)]


def with_earlier(owner: str, answer: dict) -> dict:
    """`answer` with those lines under `earlier`, when there are any: what every answer to
    `owner` passes, on the connector and on the agent's routes. It is a courtesy on another
    tool's answer: if it fails, the answer goes out as it was."""
    try:
        lines = earlier(owner)
    except Exception:
        return answer
    return {**answer, "earlier": lines} if lines else answer


def recent(owner: str) -> list[dict]:
    """What was asked to change in `owner`'s library lately and how each stands, newest first, as
    `{tool, asked, args, answer}`: what `status` shows, so an answer that came after its call
    stopped waiting can be read whole."""
    return [{"tool": c["tool"],
             "asked": datetime.fromtimestamp(c["asked"], timezone.utc).strftime(
                 "%Y-%m-%d %H:%M:%S"),
             "args": {k: v for k, v in c["args"].items() if k != "confirm"},
             "answer": _answer(c)}
            for c in line.recent(owner, tuple(_WORDING))]


def _changes(c: dict) -> bool:
    """Whether a call on the line is one of these three tools. The line also carries the reads
    only the Mac can make (`mac_reads.py`): they change nothing, so nothing is said of them
    later."""
    return c["tool"] in _WORDING


def _answer(c: dict) -> dict:
    return answered(c["tool"], c["args"], line.Result(c["state"], c["answer"]))


# ── forget: the preview, from the served copy ────────────────────────────────────

def _target(atom_id: str | None, atom_ids: list[str] | None, oracle: str | None) -> dict | None:
    """The one thing a forget names, as the local tool's own argument; None when the call names
    nothing, or more than one."""
    named = {"atom_id": (atom_id or "").strip(), "atom_ids": atom_ids or [],
             "oracle": (oracle or "").strip()}
    named = {k: v for k, v in named.items() if v}
    return named if len(named) == 1 else None


def _preview(owner: str, target: dict) -> dict:
    """What a forget would remove, read from `owner`'s served copy."""
    conn, _label = peers.open_peer(owner)
    try:
        if "oracle" in target:
            return _oracle(forget_oracle.forget(conn, target["oracle"]))
        ids = list(dict.fromkeys(target.get("atom_ids") or [target["atom_id"]]))
        rows = [conn.execute("SELECT * FROM atoms WHERE atom_id = ?", (i,)).fetchone()
                for i in ids]
    finally:
        conn.close()
    return _items_preview(ids, rows)


def _items_preview(ids: list[str], rows: list) -> dict:
    """The preview of removing the items `ids`, from their rows in the served copy (None for an
    id it lacks). An unknown id refuses the whole set, as the local tool does. The consent is
    the local one, without its sentence about a served copy."""
    unknown = [i for i, row in zip(ids, rows) if row is None]
    if unknown:
        return {"status": "not_found", "unknown": unknown,
                "message": f"Not in the library: {', '.join(unknown)}. Nothing is removed "
                           "until every id given is one of its items."}
    return {"status": "preview",
            "atoms": [{key: row[key] for key in ("atom_id", *removal.IDENTITY)} for row in rows],
            "consent": removal.consent(rows, shared=False)}


_ORACLE_KEYS = ("status", "scope", "canonical_id", "name", "atoms_kept")


def _oracle(found: dict) -> dict:
    """The local answer about one Oracle as the web gives it, a preview read from the served copy
    or the Mac's removal. Its consent becomes the local sentences that are true said from here;
    the ones that count refresh registrations, which the copy does not carry, or offer
    `delete_atoms`, which the web does not, are left out with the counts behind them."""
    if "consent" not in found:
        return found            # nobody matches, or several do: the candidates to choose from
    return {**{key: found[key] for key in _ORACLE_KEYS},
            "consent": [forget_oracle.stops_tracking(found["name"], found["canonical_id"]),
                        forget_oracle.atoms_remain(found["atoms_kept"]),
                        *forget_oracle.AFTERWARDS]}


# ── each tool's answer, as given here ────────────────────────────────────────────

def _why(said: dict) -> str:
    """The reason an answer gives, under the key its tool keeps one in; else its status."""
    return next((said[key] for key in ("message", "detail", "error", "reason") if said.get(key)),
                said["status"])


def _saved(got: dict) -> dict:
    """The Mac's hopper answer as it is: a confirmed save names nothing the web lacks."""
    return got


def _saved_line(args: dict, said: dict) -> str:
    link = args["reference"]
    if said["status"] == "saved":
        return f"{link} is saved in the library."
    if said["status"] == "already_present":
        return f"{link} was already in the library."
    return f"{link} was not saved: {_why(said)}"


# What only the Mac's own host can use of a forget answer: its counts of internal rows.
_FORGET_INTERNAL = ("references", "snapshot", "shared")


def _forgotten(got: dict) -> dict:
    """The Mac's forget answer without its internal counts. An Oracle's goes through `_oracle`.
    For items, the local consent ends with a sentence about the served copy and its uploads when
    the install shares (`removal.consent`, `shared`); that one is left out."""
    if got.get("scope") == "oracle":
        return _oracle(got)
    out = {key: value for key, value in got.items() if key not in _FORGET_INTERNAL}
    if got.get("shared"):
        out["consent"] = got["consent"][:-1]
    return out


def _forgotten_line(args: dict, said: dict) -> str:
    if said["status"] == "forgotten":
        if said["scope"] == "oracle":
            return f"{said['name']} is no longer followed."
        if said["scope"] == "atoms":
            return f"{len(said['atoms'])} items are removed from the library."
        return f"{said['description'] or said['atom_id']} is removed from the library."
    what = args.get("oracle") or args.get("atom_id") or f"{len(args['atom_ids'])} items"
    if said["status"] == "not_found":
        return f"{what} was not found in the library, so nothing was removed."
    return f"{what} was not removed: {_why(said)}"


# What only the Mac's own host can use of an `oracle` confirm or ingest: where the pull stands,
# in terms of the Mac's own tools and of the Mac itself. The web has no tool that follows a pull.
_ORACLE_INTERNAL = ("message", "picks")


def _oracle_written(got: dict) -> dict:
    """The Mac's answer to an `oracle` confirm, ingest, merge or decline: who was confirmed,
    refused or not found, each confirmed entry with the `said` line to read back, and a venue's
    subject list; or the merged Oracle, or the websites kept links, with its `said` line."""
    if "error" in got:
        return {"status": "error", "message": got["error"]}
    return {"status": "ok", **{k: v for k, v in got.items() if k not in _ORACLE_INTERNAL}}


def _oracle_written_line(args: dict, said: dict) -> str:
    if said["status"] != "ok":
        return f"Your people were not changed: {_why(said)}"
    if args["action"] == "ingest":
        return "Opyt asked again for their writing."
    if args["action"] in ("merge", "decline"):
        return said["said"]
    lines = [entry["said"] for entry in said.get("confirmed") or []]
    lines += [f"{r['handle']} was not added: {r['reason']}." for r in said.get("refused") or []]
    lines += [f"{h} could not be found, so it was not added." for h in said.get("unresolved") or []]
    return " ".join(lines) or "Nobody was added."


def _people_queued(args: dict, away: Away | None) -> str:
    """A confirm, an ingest, a merge or a decline left for the Mac: the people it names, and when
    the Mac was last on (ruled 2026-12-06). `status` says whether it went through. `away` is None when the
    call is read back later from `status`, which knows neither."""
    names = away.names if away else {}
    named = [names.get(cid, cid) for cid in args.get("canonical_ids") or []]
    if args["action"] == "ingest":
        whose = f"{told.people(named)}'s" if named else "your Oracles'"
        said = f"Opyt will ask again for {whose} writing when your Mac is next on."
    elif args["action"] == "merge":
        said = f"{told.people(named)} will be made one Oracle when your Mac is next on."
    elif args["action"] == "decline":
        said = (f"{told.people(named)}'s websites will stay links, not pulled, when your Mac is "
                f"next on.")
    else:
        said = f"{told.people(named + list(args.get('add_handles') or []))} will be added when " \
               f"your Mac is next on."
    return f"{said} {last_on(away.seen, away.now)}" if away else said


def last_on(seen: float | None, now: float) -> str:
    """When the Mac was last on, as a person says it."""
    if seen is None:
        return "It has not been on since Opyt was linked here."
    minutes = max(1, round((now - seen) / 60))
    if minutes < 60:
        return "It was last on a minute ago." if minutes == 1 else \
            f"It was last on {minutes} minutes ago."
    hours = round(minutes / 60)
    if hours < 48:
        return "It was last on an hour ago." if hours == 1 else f"It was last on {hours} hours ago."
    return f"It was last on {round(hours / 24)} days ago."


def _oracle_read(got: dict) -> dict:
    """The Mac's answer to an `oracle` read. A stuck pick's `step` is kept only when it is an
    `oracle` call the web takes; any other names a tool or a setting on the Mac itself."""
    if not got.get("picks"):
        return got
    return {**got, "picks": [_web_pick(p) for p in got["picks"]]}


def _web_pick(pick: dict) -> dict:
    stuck = pick.get("stuck")
    if not stuck or _web_step(stuck.get("step")):
        return pick
    return {**pick, "stuck": {k: v for k, v in stuck.items() if k != "step"}}


def _web_step(step: str | None) -> bool:
    return bool(step) and step.startswith("oracle(") and "force" not in step


def _oracle_read_line(args: dict, said: dict) -> str:
    action = args["action"]
    if "error" in said or said.get("status") == "failed":
        return f"Your people's {action} did not come: {_why(said)}"
    return f"Your people's {action} is ready: `status` returns it."


# ── what is said of each kind of call ────────────────────────────────────────────

class _Wording(NamedTuple):
    """What the web says about one kind of call."""
    done: Callable[[dict], dict]         # the Mac's answer, as given here
    line: Callable[[dict, dict], str]    # an outcome nobody waited for, in one line: from the
                                         # call's arguments and its answer here
    working: str                         # taken, not finished
    later: str | Callable[[dict, Away | None], str] | None
                                         # not taken: a sentence, or one made from the call's
                                         # arguments and `Away`; None when there is nothing to do
                                         # later
    failed: str                          # the Mac could not run it and gave no reason
    unavailable: str | None = None       # not taken, and nothing to do later


_WORDING = {
    "hopper": _Wording(
        _saved, _saved_line,
        "It's being saved now. `status` says how it ends.",
        "It'll be in your library when your computer is next on.",
        "The link could not be saved."),
    "forget": _Wording(
        _forgotten, _forgotten_line,
        "It's being removed now. `status` says how it ends.",
        "It'll be removed from your library when your computer is next on.",
        "It could not be removed."),
    "oracle": _Wording(
        _oracle_written, _oracle_written_line,
        "Your people are being changed now. `status` says how it ends.",
        _people_queued,
        "Your people could not be changed."),
}
# `oracle`'s screen, candidates, progress and map.
_ORACLE_SHOWING = _Wording(
    _oracle_read, _oracle_read_line,
    "It is still being put together. `status` returns it once it is done.",
    None,
    "Your people could not be read.",
    "Your people can't be shown right now: your computer isn't on. Try again once it's awake "
    "with Opyt running.")


def _wording(tool: str, args: dict) -> _Wording:
    if tool == "oracle" and args["action"] not in _ORACLE_WRITES:
        return _ORACLE_SHOWING
    return _WORDING[tool]
