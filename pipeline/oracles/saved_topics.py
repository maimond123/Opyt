"""
pipeline/oracles/saved_topics.py — the user's topics, from what they saved: their `user-saved`
items grouped by their words (`word_groups`), and the screen's candidates whose saves sit mostly
in each. The screen prints them before its source groups.

A decision on plain values: item texts and the ranked candidates in, topics out. Only the user's
own saves are grouped, so a post an Oracle linked to never shapes a topic. Nothing here names a
topic: the host names each from its `words` and leaves out one with no clear subject. Topics are
computed for each answer and never stored.
"""
from __future__ import annotations

import re
from collections import Counter

from pipeline.oracles import word_groups
from pipeline.oracles.ranking import Candidate

# Below this many saves the topics are a list of items, not groups (two groups of 25).
MIN_ITEMS = 50
# The most recent saves grouped. The grouping's cost grows with the cube of the count, and the
# screen is answered while the user waits: 1,184 saves take under a second.
MAX_ITEMS = 2_000
# The candidates named per topic, in the screen's rank order.
PEOPLE_SHOWN = 5

# What every rendered item carries and no subject is: the frontmatter, the "# Name — date"
# heading an X post opens with (it would make an author's name a topic word), and the line a
# deleted quoted post leaves.
_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
_POST_HEADING = re.compile(r"^# .* — \d{4}-\d{2}-\d{2}$", re.M)
_QUOTE_GONE = re.compile(r"\[quoted tweet unavailable\]", re.I)


def topics(items: list[tuple[str | None, str]], ranked: list[Candidate]) -> list[dict]:
    """The user's saved items as `(author entity id, text)` → topics, largest first, each
    `{words, items, people}`: its distinctive words, how many saves it holds, and the top
    `PEOPLE_SHOWN` of `ranked` placed in it, in rank order, as `{canonical_id, name}`.

    A candidate is placed under the topic holding most of their saves (a tie goes to the larger
    topic); one with no saves (followed only) is placed nowhere. Too few saves give no topics."""
    if len(items) < MIN_ITEMS:
        return []
    groups, _ = word_groups.group([[_subject_text(text)] for _, text in items])
    topic_of = {i: t for t, g in enumerate(groups) for i in g["members"]}
    by_author: dict[str, Counter] = {}
    for i, (who, _) in enumerate(items):
        if who:
            by_author.setdefault(who, Counter())[topic_of[i]] += 1

    people: list[list[dict]] = [[] for _ in groups]
    for cand in ranked:
        counts = Counter()
        for member in cand.members:
            counts.update(by_author.get(member, {}))
        if not counts:
            continue
        home = min(counts, key=lambda t: (-counts[t], t))
        if len(people[home]) < PEOPLE_SHOWN:
            people[home].append({"canonical_id": cand.canonical_id,
                                  "name": cand.name or cand.handle})

    return [{"words": g["words"], "items": len(g["members"]), "people": people[t]}
            for t, g in enumerate(groups)]


def _subject_text(text: str) -> str:
    return _QUOTE_GONE.sub(" ", _POST_HEADING.sub(" ", _FRONTMATTER.sub("", text)))
