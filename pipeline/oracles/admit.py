"""
pipeline/oracles/admit.py — adding people, and asking for their work: the `confirm` and `ingest`
flows, the one way in for a person on every surface.

`confirm` admits screen picks and raw handles to the roster, refusing what cannot be an Oracle
before the first write, and says of each pick who they are and what was already true, for the
host to read back. It then records what the picks are owed (`record`, `asked`) and wakes the
scrapers: nothing is pulled in the call, which returns within a second.

`record`, for each pick:
  • registers the pairs it has now (`seed_from_entities`), so `progress` sees an X Oracle's
    timeline before the scrapers start (they seed again when they do);
  • stores the subject filter on the Oracle's OpenAlex pair, where archives reads it
    (`topics.store_scholar_topics`);
  • asks for no papers from a research venue whose subjects are not chosen: a venue publishes far more than one pull holds, and
    unfiltered it would be its newest 2,000 papers with no sign the rest was cut. The answer
    carries the venue's subject list to choose from (`_venue_ask`);
  • turns `since_last` into a check (`checks.request_check`), not an ask: the newest posts at
    your priority, with nothing else pulled again. Whatever else the call names is still asked,
    and someone never asked for and never pulled gets their first ask in full;
  • writes the ask (`record_ask`, which only widens), with the host's URLs and
    `rediscover`, and reopens the milestones the new ask makes owed again;
  then wakes the scrapers once.

A handle or URL that is a website discovery saved for an Oracle is the user's yes to pulling it
(`site_answers`, the answer to `progress`'s question): it names no new person, so it lands on that
Oracle with the site owed its first pull.

`merge` makes two Oracles one person on the user's word, the answer to a `lookalikes` ask, and
`decline` keeps an Oracle's websites links on the user's word, the no to `progress`'s "Pull it?".

`ask_again` is `ingest`: a wider window, subjects, a top-up or a rediscovery for Oracles already
confirmed. No consent is read here, or anywhere in the scrapers: OPYT never asks.

Two entry paths into ONE `oracles` row per confirmed canonical entity:
  • a RANKED pick — a `canonical_id` straight off the SCREEN; already resolved (Stage 3), so
    confirm just writes the row.
  • a RAW handle or URL (free-form floor) — refused when it links one page of a site
    (`one_page`), then matched against the store with no network call (`match_local_roster`),
    so a person Opyt already knows lands on their cluster. Only a
    new one is checked for a root Opyt cannot pull (`unsupported_root`), then RESOLVED AT
    CONFIRM: mint the per-platform entity, fetch its `identity_links`, put it on the roster, then
    recompute `canonical_id` so a pasted handle that cross-links an existing entity MERGES. On
    the roster first, because the links never make two confirmed Oracles one: a pick that
    cross-links an Oracle stays its own and the user is asked (`lookalikes`). A handle that
    can't resolve is reported (`unresolved`), never crashes confirm, and never writes a
    half-baked oracle.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

from pipeline.ingestion.utils import log
from pipeline.kb import resolve
from pipeline.kb import schema
from pipeline.kb.writes import write_tx
from pipeline.oracles import checks
from pipeline.oracles import identify
from pipeline.oracles import lookalikes
from pipeline.oracles import milestones
from pipeline.oracles import pairs
from pipeline.oracles import review_items
from pipeline.oracles import roster
from pipeline.oracles import site_answers
from pipeline.oracles import told
from pipeline.oracles import topics
from pipeline.oracles import windows
from pipeline.oracles.asks import ask_for
from pipeline.oracles.asks import ask_for_head
from pipeline.oracles.asks import record_ask
from pipeline.oracles.asks import wake
from pipeline.oracles.reference import match_local_roster
from pipeline.oracles.reference import one_page
from pipeline.oracles.reference import unsupported_root
from pipeline.oracles.registry import init_state_schema
from pipeline.platforms import connections
from pipeline.timeparse import utc_now
from pipeline.worker import liveness
from pipeline.oracles.sources.timeline.walks import x_pairs
from pipeline.oracles.sources import scraper_tables


def confirm(conn, canonical_ids: list[str] | None = None,
            add_handles: list[str] | None = None) -> dict:
    """Commit the user's Oracle picks. `canonical_ids` are ranked-list picks (resolved already);
    `add_handles` are free-form floor entries, matched in the store first and resolved at
    confirm when new. Idempotent — re-confirming a canonical refreshes it without re-adding.
    Writes only the roster, and a yes to a website discovery saved (`site_answers.pull`): what
    the picks are owed is the tool's next step (`confirm_picks`).
    Returns {confirmed, refused, unresolved, unknown, total_oracles}:
      • confirmed  — one entry per pick written to `oracles` (`_admit`): who it is and what was
                     already true of them. A website said yes to is the entry of its Oracle,
                     `source` "site", with the line to read back.
      • refused    — [{handle, reason}]: a handle or URL that cannot be an Oracle's root, or a
                     link to one page of a site. Every refusal is decided before the first write.
      • unresolved — raw handles a fetch couldn't resolve (report to the user; nothing written).
      • unknown    — canonical_ids with no entity row (a bad or hallucinated id; not written).

    Whether a pick is one person is the user's call alone; nothing here or in the host refuses
    or questions one.
    """
    known = [cid for cid in dict.fromkeys(canonical_ids or [])
             if schema.get_entity(conn, cid) is not None]
    unknown = [cid for cid in dict.fromkeys(canonical_ids or []) if cid not in known]
    handles, refused, sites = [], [], []
    for raw in dict.fromkeys(h.strip() for h in (add_handles or []) if h and h.strip()):
        if found := site_answers.named(conn, raw):
            sites += [(raw, item) for item in found]
            continue
        match = _known(conn, raw)
        # A page of a site is refused even on a site the store knows: adding it would follow
        # the whole site (`one_page`).
        why = (None if match else unsupported_root(raw)) or one_page(raw)
        if why:
            refused.append({"handle": raw, "reason": why})
        else:
            handles.append((raw, match))

    confirmed, unresolved = [], []
    for cid in known:
        confirmed.append(_admit(conn, cid, source="screen", in_roster=True))
    for raw, match in handles:
        if match:
            confirmed.append(_admit(conn, match["canonical_id"], source="screen",
                                    in_roster=True, handle=raw))
            continue
        eid = identify.mint(conn, raw)
        if not eid:
            unresolved.append(raw)
            continue
        # On the roster before the resolve that places it, so the links cannot fold it into
        # another confirmed Oracle (`resolve`): only the user's merge does that.
        already = roster.on_roster(conn, eid)
        roster.upsert_oracle(conn, eid, source="freeform")
        resolve.resolve_entities(conn)
        # A new handle that cross-links someone already stored merges into their cluster: it
        # was in the roster, though the handle itself was not.
        merged = len(schema.entities_for_canonical(conn, schema.current_canonical(conn, eid))) > 1
        confirmed.append(_admit(conn, eid, source="freeform", in_roster=merged, handle=raw,
                                already=already))
    for raw, item in sites:
        confirmed.append({**site_answers.pull(conn, item), "source": "site",
                          "was_already_oracle": True, "was_in_roster": True, "handle": raw})

    return {
        "confirmed": confirmed,
        "refused": refused,
        "unresolved": unresolved,
        "unknown": unknown,
        "total_oracles": len(roster.heads(conn)),
    }


def _known(conn, raw: str) -> dict | None:
    """The stored person a handle or URL already names, found with no network call, or None. A
    GitHub account never joins a person's cluster, so a known one is no person to add."""
    match = match_local_roster(conn, raw)
    if match and match["canonical_id"].startswith("github:"):
        return None
    return match


def _admit(conn, cid: str, *, source: str, in_roster: bool, handle: str | None = None,
           already: bool | None = None) -> dict:
    """Write one pick's roster row and say who it is, with what was true before the write
    (`already`, when the caller wrote first)."""
    already = roster.on_roster(conn, cid) if already is None else already
    head = schema.current_canonical(conn, cid)
    name = roster.name_for(conn, head)
    # A re-confirm refreshes the row the person already has. A second row under a head that has
    # since moved would be a second confirmed Oracle in one cluster, which the next resolve holds
    # apart (`resolve`, links never make two Oracles one).
    row = roster.oracle_row(conn, cid)
    roster.upsert_oracle(conn, row["canonical_id"] if row else cid, name=name, source=source)
    entry = {"canonical_id": head, "name": name, "source": source,
             "was_already_oracle": already, "was_in_roster": in_roster or already,
             "said": said_of(name, handle or head, already=already, in_roster=in_roster)}
    if handle:
        entry["handle"] = handle
    return entry


def said_of(name: str | None, ref: str, *, already: bool, in_roster: bool) -> str:
    """One line naming a confirmed pick and what was already true of them, for the host to read
    back: a nameless or unexpected pick is seen when it is added, not after its writing lands."""
    who = name or f"{ref}, which has no name on record,"
    if already:
        return f"{who} was already one of your Oracles."
    if in_roster:
        return f"{who} was already in your roster from what you follow, and is now an Oracle."
    return f"{who} is new to your library, and is now an Oracle."


def record(conn: sqlite3.Connection, canonical_ids, win: windows.Windows, *,
           scholar_topics: list[str] | None = None,
           rediscover: bool = False, now: datetime | None = None) -> dict:
    """Record what these picks are owed and wake the scrapers (the module docstring). Returns
    `{needs_topics, checked, woken}`: the venues given no paper ask, the picks checked rather
    than asked, and whether the wake was written."""

    init_state_schema(conn)
    scraper_tables.init_schema(conn)                # a tool may be the first writer on a fresh store
    heads = list(dict.fromkeys(schema.current_canonical(conn, c) for c in canonical_ids))
    try:
        pairs.seed_from_entities(conn, canonical_ids=heads, include_x=connections._connected_x())
    except Exception as exc:
        log(f"[asks] could not register pairs now; the scrapers do when they start: "
            f"{type(exc).__name__}: {exc}")

    needs_topics, checked, recorded = [], [], False
    for cid in heads:
        if scholar_topics is not None:
            topics.store_scholar_topics(conn, cid, scholar_topics)
        venue = topics.is_venue_id(cid) and not topics.has_topic_filter(conn, cid)
        if venue:
            needs_topics.append(cid)
        # Under the ask already on record for this Oracle, whatever anchor it was written with.
        prior = ask_for_head(conn, cid)
        ask = win
        if win.check:
            if checks.request_check(conn, cid, now=now):
                checked.append(cid)
            if prior is None and not any(r.last_pulled_at for r in x_pairs(conn, cid)):
                # a top-up of someone never pulled is their first ask
                ask = windows.parse(now=now or utc_now())
        if not (ask.asks or rediscover):
            continue
        key = prior.canonical_id if prior is not None else cid
        record_ask(conn, key, x_from=ask.x_from, web_from=ask.web_from,
                         scholar_from=None if venue else ask.scholar_from,
                         rediscover=rediscover, now=now)
        widened = prior is None or prior.x_from != ask_for(conn, key).x_from
        told.reopen(conn, key, ["archives", "stuck", *(["reach"] if widened else [])])
        recorded = True
    return {"needs_topics": needs_topics, "checked": checked,
            "woken": recorded and wake()}


def confirm_picks(conn, *, canonical_ids, add_handles, x_lookback=None, web_lookback=None,
             scholar_lookback=None, scholar_topics=None) -> dict:
    """action='confirm' — commit the picks, record what each is owed, wake the background
    scrapers. Starts nothing and returns within a second. See `oracle()`."""

    if not canonical_ids and not add_handles:
        return {"error": "confirm needs canonical_ids=[...] (kept picks) and/or "
                         "add_handles=[...] (raw handles to add)."}
    if scholar_topics is not None and len(canonical_ids or []) + len(add_handles or []) != 1:
        return {"error": _ONE_ORACLE_TOPICS}
    try:
        win = windows.parse(x_lookback, web_lookback, scholar_lookback, now=utc_now())
    except ValueError as e:
        return {"error": f"{e}. Nothing was written."}
    out = confirm(conn, canonical_ids=canonical_ids, add_handles=add_handles)
    if not out["confirmed"]:
        return out
    people = [e["canonical_id"] for e in out["confirmed"] if e["source"] != "site"]
    owed = (asked(conn, people, win, scholar_topics=scholar_topics) if people
            else {"needs_topics": []})
    if yes := [e["canonical_id"] for e in out["confirmed"] if e["source"] == "site"]:
        # A yes to a website owes its first pull (`site_answers.pull`) and asks nothing new of
        # its Oracle: a new ask would pull their other web sources again. Wake the scrapers for it.
        wake()
        owed["picks"] = [*owed.get("picks", []),
                         *milestones.for_picks(conn, [c for c in yes if c not in people])]
        owed.setdefault("message", _still_to_come(owed["picks"]))
    venues = {v["canonical_id"]: v for v in owed.pop("needs_topics")}
    for entry in out["confirmed"]:
        # A VENUE IS THE ONE ROOT WHOSE DEFAULT IS WRONG. Every other root pulls in full; a venue
        # is 63,565 works (ChemRxiv, measured), so it is confirmed with no paper ask
        # until its subjects are chosen, and its subject list comes back here to choose from.
        venue = venues.get(entry["canonical_id"])
        if venue:
            entry.update(needs_topics=True, **{k: v for k, v in venue.items()
                                               if k not in ("canonical_id", "name")})
    # A pick that the links tie to another Oracle stays its own; the user is asked here, once.
    if asks := lookalikes.tell(conn):
        owed["lookalikes"] = asks
    return {**out, **owed}


def decline(conn: sqlite3.Connection, canonical_ids: list[str] | None) -> dict:
    """action='decline' — the user said no to pulling the websites `progress` asked about for
    these Oracles: each stays a link and is not asked about again. Every refusal comes before the
    write. Returns `{declined: [{canonical_id, name, sites}], said}` or `{error}`."""
    ids = list(dict.fromkeys(canonical_ids or []))
    if not ids:
        return {"error": "decline takes canonical_ids: the Oracles whose websites the user said "
                         "not to pull. Nothing was written."}
    strangers = [c for c in ids if not roster.on_roster(conn, c)]
    if strangers:
        return {"error": f"{', '.join(strangers)} is not a confirmed Oracle. Nothing was "
                         f"written."}
    heads = list(dict.fromkeys(schema.current_canonical(conn, c) for c in ids))
    waiting = review_items.waiting_by_head(conn)
    site_answers.decline(conn, [it for head in heads for it in waiting.get(head, [])])
    declined, said = [], []
    for head in heads:
        name = roster.name_for(conn, head) or head
        sites = [site_answers.shown(it["source_url"]) for it in waiting.get(head, [])]
        declined.append({"canonical_id": head, "name": name, "sites": sites})
        said.append(f"{told.people(sites)} {'stays a link' if len(sites) == 1 else 'stay links'}"
                    f": Opyt won't pull {'it' if len(sites) == 1 else 'them'} or ask again."
                    if sites else f"Nothing of {name}'s was waiting for an answer.")
    return {"declined": declined, "said": " ".join(said)}


_ONE_ORACLE_TOPICS = ("scholar_topics narrows ONE Oracle's paper corpus, and this call covers "
                      "several. Pass it with exactly one pick (canonical_ids=[the person or "
                      "venue]).")


def asked(conn, ids: list[str], win, *, scholar_topics=None, rediscover: bool = False) -> dict:
    """Record what these picks are owed and say where each stands. Shared by `confirm` and
    `ingest`, which differ only in how they name the picks.

    Returns `{picks, message, needs_topics, [checking]}`, `needs_topics` holding one
    `_venue_ask` per research venue whose subjects are not chosen. The picks' milestones are
    stamped as shown: the host is holding them, so the rider on the next call does not say them
    again."""

    rec = record(conn, ids, win, scholar_topics=scholar_topics,
                      rediscover=rediscover)
    picks = milestones.for_picks(conn, ids)
    told.mark_shown(conn, picks)
    out = {"picks": picks, "message": _still_to_come(picks),
           "needs_topics": [_venue_ask(conn, cid) for cid in rec["needs_topics"]]}
    if rec["checked"]:
        out["checking"] = [p["name"] for p in picks if p["canonical_id"] in rec["checked"]]
    return out


def _venue_ask(conn, cid: str) -> dict:
    """What the host needs to choose a research venue's subjects: the venue, its subject list
    from OpenAlex (`scholar_topics`), and the next call. OpenAlex refuses once its daily limit is
    spent (HTTP 429, seen 2026-12-05 and -06); then the list is missing and the note says how to
    ask for it again. The venue stays confirmed either way."""
    name = roster.name_for(conn, cid) or cid
    subjects = topics.scholar_topic_counts(conn, cid)
    out = {"canonical_id": cid, "name": name}
    head = (f"{name} is a research VENUE, not a person: it publishes far more than one reader "
            f"follows, so none of its papers are pulled until the user picks the subjects they "
            f"read.")
    if subjects:
        out["scholar_topics"] = subjects
        out["note"] = (f"{head} Show them the subjects under `scholar_topics.topics` and ask which "
                       f"they want, then pass those ids as `scholar_topics` to "
                       f"`oracle(action='ingest', canonical_ids=['{cid}'])`.")
    else:
        out["note"] = (f"{head} Its subject list could not be fetched just now (OpenAlex did not "
                       f"answer). Tell the user so; `oracle(action='ingest', "
                       f"canonical_ids=['{cid}'])` without `scholar_topics` asks for the list "
                       f"again, later.")
    return out


def _still_to_come(picks: list[dict]) -> str:
    """What to tell the user about what is still to come.

    It promises background work only on the worker's own word:
    `liveness.repair_or_report_cached`, the cached `repair_or_report`, and nothing else. A user told
    their writers are on the way stops waiting for a pull nothing is running. Unknown
    is not yes: it says where to look and promises nothing."""

    owing = [p["name"] for p in picks if milestones.owes(p)]
    if not owing:
        return "Everything asked for these writers is already in."
    names = told.people(owing)
    report = liveness.repair_or_report_cached()
    if report.get("ok") is False:
        return (f"I've asked for {names}'s writing, but nothing is collecting it yet: "
                f"{(report.get('cause') or 'the background helper is not running').rstrip('.')}."
                + (f" {report['step']}" if report.get("step") else ""))
    if report.get("ok"):
        return (f"{names}'s writing is coming in on its own, and nothing waits on this "
                f"conversation. Keep your Mac open and awake while it runs: with the lid closed "
                f"on battery it pauses, and picks up again when the Mac wakes. "
                f"`oracle(action='progress')` shows where each stands.")
    return (f"I've asked for {names}'s writing. `oracle(action='progress')` shows where each "
            f"stands.")


def ask_again(conn, *, canonical_ids, force: bool, x_lookback, web_lookback,
            scholar_lookback=None, scholar_topics=None) -> dict:
    """action='ingest' — ask again for confirmed Oracles: a wider window, subjects, a top-up
    (`since_last`, a check of their newest posts) or a fresh discovery (`force`). Records the ask
    and wakes the background scrapers; starts nothing. See `oracle()`."""

    picks = roster.confirmed_oracles(conn)
    if canonical_ids:
        want = {schema.current_canonical(conn, c) for c in canonical_ids}
        picks = [o for o in picks if o["canonical_id"] in want]
    if not picks:
        return {"error": "no confirmed Oracles to ingest — run action='confirm' first "
                         "(or pass canonical_ids of confirmed Oracles)."}
    # A topic selection names ONE person's subjects, so it may not be sprayed across a batch:
    # `canonical_ids` defaults to every confirmed Oracle, and narrowing all of them to one
    # researcher's topics is a change no later call undoes for the ones it was not meant for.
    if scholar_topics is not None and len(picks) != 1:
        return {"error": _ONE_ORACLE_TOPICS}
    try:
        win = windows.parse(x_lookback, web_lookback, scholar_lookback, now=utc_now())
    except ValueError as e:
        return {"error": f"{e}. Nothing was written."}
    return asked(conn, [o["canonical_id"] for o in picks], win, scholar_topics=scholar_topics,
                  rediscover=force)


def merge(conn: sqlite3.Connection, canonical_ids: list[str] | None) -> dict:
    """action='merge' — make two confirmed Oracles one, on the user's word (`lookalikes` asks
    for it). Stored in `oracle_merges`, which every resolve honours. Every refusal comes before
    the write. Returns `{merged, name, said}` or `{error}`."""
    ids = list(dict.fromkeys(canonical_ids or []))
    if len(ids) != 2:
        return {"error": "merge takes exactly two canonical_ids: the two Oracles the user said "
                         "are one person. Nothing was written."}
    heads = [schema.current_canonical(conn, c) for c in ids]
    strangers = [c for c in ids if not roster.on_roster(conn, c)]
    if strangers:
        return {"error": f"{', '.join(strangers)} is not a confirmed Oracle; merge joins two "
                         f"Oracles. Nothing was written."}
    names = [roster.name_for(conn, h) or h for h in heads]
    if heads[0] == heads[1]:
        return {"merged": heads[0], "name": names[0],
                "said": f"{names[0]} is already one Oracle."}
    with write_tx(conn, site="admit.merge"):
        conn.execute("INSERT OR IGNORE INTO oracle_merges (a, b) VALUES (?, ?)",
                     tuple(sorted(heads)))
    resolve.resolve_entities(conn)
    head = schema.current_canonical(conn, heads[0])
    name = roster.name_for(conn, head) or head
    return {"merged": head, "name": name,
            "said": f"{names[0]} and {names[1]} are now one Oracle, {name}."}
