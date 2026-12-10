"""
pipeline/oracles/lookalikes.py — two confirmed Oracles that look like one person: the ask. The
user's answer is `oracle(action='merge')`, the flow `admit.merge`.

The links never make two confirmed Oracles one (ruled 2026-12-06,
docs/plans/2026-12-06-oracle-follow-ups.md). `resolve` refuses such a join and records it in
`oracle_lookalikes`, rewritten by every run. Here each pair is said once (`tell`, on `confirm`
and `progress`), as "These two Oracles look like the same person (Noah Smith's X links
noahpinion.blog). Merge them?". A yes is `admit.merge`: the user's word, stored in `oracle_merges` and
honoured by every later resolve, so it outlives the recompute. A no needs nothing: the pair is
not said again.
"""

from __future__ import annotations

import sqlite3

from pipeline.kb import schema
from pipeline.oracles import roster
from pipeline.oracles import told


def tell(conn: sqlite3.Connection) -> list[dict]:
    """The pairs not yet said, each `{canonical_ids, names, because, note}`, and stamped as said.
    A pair one of whose Oracles was forgotten, or that a merge already made one, is not said."""
    try:
        rows = conn.execute("SELECT a, b, url, via FROM oracle_lookalikes ORDER BY a, b").fetchall()
    except sqlite3.OperationalError:
        return []                                  # a store from before the table: nothing held
    told.init_schema(conn)                         # the ledger the stamp goes in, on a fresh store
    shown = told.lookalikes_shown(conn)
    out, said = [], []
    for a, b, url, via in rows:
        if (a, b) in shown or not (roster.on_roster(conn, a) and roster.on_roster(conn, b)):
            continue
        heads = [schema.current_canonical(conn, a), schema.current_canonical(conn, b)]
        if heads[0] == heads[1]:
            continue
        names = [roster.name_for(conn, h) or h for h in heads]
        claimer = None
        if via:
            claimer = (roster.name_for(conn, schema.current_canonical(conn, via)) or via,
                       via.split(":", 1)[0])
        out.append(asked(heads, names, url, claimer))
        said.append((a, b))
    told.mark_lookalikes_shown(conn, said)
    return out


_PLATFORM = {"x": "X", "substack": "Substack", "blog": "site", "openalex": "OpenAlex record",
             "scholar": "scholar profile"}


def asked(heads: list[str], names: list[str], url: str,
          claimer: tuple[str, str] | None) -> dict:
    """What the host is told of one pair. Pure. `claimer` is `(name, platform)` of the entity whose
    link would join them, None when both are the address itself."""
    if claimer:
        because = f"{claimer[0]}'s {_PLATFORM.get(claimer[1], claimer[1])} links {url}"
    else:
        because = f"both are {url}"
    return {"canonical_ids": heads, "names": names, "because": because,
            "note": (f"These two Oracles, {names[0]} and {names[1]}, look like the same person "
                     f"({because}). Ask the user whether to merge them. Only on a "
                     f"yes, call `oracle(action='merge', canonical_ids={heads!r})`; on a no, do "
                     f"nothing, and this is not asked again.")}
