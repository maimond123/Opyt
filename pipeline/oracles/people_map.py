"""
pipeline/oracles/people_map.py — the people map, `oracle(action='map')`: the people the user reads,
grouped by what they write, and which of the user's Oracles sit in each group.

Words only: each sampled person's posts (`probe_store`) grouped by `word_groups`, so both tiers
take this one path. The scan never samples a confirmed Oracle, so each Oracle is placed from their
own posts, projected onto the same words.

Nothing here names or judges a group. The host names each from its `words` and `central` people
and leaves out a group with no clear subject: no model call of OPYT's own decides it,
the rule the screen keeps for organisations.
"""
from __future__ import annotations

import sqlite3

from pipeline.oracles import probe_store, roster, word_groups

# Below this many sampled people a map is a list, not groups.
MIN_PEOPLE = 50
# How many of an Oracle's most recent items place them.
ORACLE_ITEMS = 400

NOTE = ("Name each group in a few plain words from its `words` and `central` people. Leave out any "
        "group with no clear subject (chatter, politics, one language): do not mention it. For "
        "each group you keep, give its name, the people central to it, and which of the user's "
        "Oracles sit in it, saying plainly when none do: that is where a new Oracle would add "
        "the most. Nothing about how the map was made.")


def people_map(conn: sqlite3.Connection) -> dict:
    """action='map' — gather the texts, group them, and describe each group. See `oracle()`."""
    texts = probe_store.texts_by_person(conn)
    if len(texts) < MIN_PEOPLE:
        return {"people": len(texts), "groups": [],
                "note": (f"Only {len(texts)} people have been sampled so far, too few to group. "
                         f"Say so in one line; the background scan samples more over the "
                         f"following days.")}
    oracles = _oracle_texts(conn)
    people = sorted(texts)
    groups, placed = word_groups.group([texts[p] for p in people], list(oracles.values()))
    names = _names(conn, people)
    labels = list(oracles)
    out = []
    for g in groups:
        out.append({"people": len(g["members"]),
                    "words": g["words"],
                    "central": [names.get(people[i]) or people[i] for i in g["central"]],
                    "oracles": [labels[o] for o, home in enumerate(placed) if home == g["id"]]})
    answer = {"people": len(people), "groups": out, "note": NOTE}
    unplaced = [labels[o] for o, home in enumerate(placed) if home is None]
    if unplaced:
        answer["oracles_not_placed"] = unplaced
    return answer


# ── gather ──────────────────────────────────────────────────────────────────────

def _oracle_texts(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Each confirmed Oracle's most recent item texts, by display name."""
    out = {}
    for o in roster.confirmed_oracles(conn):
        ids = [m["entity_id"] for m in o["members"]]
        name = o["name"] or roster.name_for(conn, o["canonical_id"]) or o["canonical_id"]
        out[name] = [r[0] or "" for r in conn.execute(
            "SELECT b.text FROM bodies b JOIN atoms a ON a.atom_id = b.atom_id "
            "WHERE a.who_id IN (%s) ORDER BY a.when_ts DESC LIMIT ?" % ",".join("?" * len(ids)),
            [*ids, ORACLE_ITEMS])]
    return out


def _names(conn: sqlite3.Connection, who_ids: list[str]) -> dict[str, str]:
    wanted = set(who_ids)
    return {r[0]: r[1] for r in conn.execute("SELECT entity_id, name FROM entities "
                                             "WHERE name IS NOT NULL") if r[0] in wanted}
