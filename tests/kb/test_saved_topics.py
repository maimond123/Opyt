"""saved_topics — the user's saves grouped by their words, with the screen's candidates placed.

What would go wrong quietly: topics that change between two screens of the same store, a person
listed under a topic that holds the fewest of their saves, an author's name standing in for a
subject, and topics invented from a handful of saves.
"""
from __future__ import annotations

import random

from pipeline.oracles import saved_topics
from pipeline.oracles.ranking import Candidate

TOPICS = {
    "crypto": "rollup validator stablecoin ledger onchain wallet token bridge staking custody",
    "biology": "protein enzyme genome cell clinical assay antibody tissue receptor mutation",
    "rl": "rl environments reward rollouts policy gym simulator agents benchmark trajectories",
    "security": "exploit vulnerability fuzzing malware sandbox patch attacker bug bounty zero-day",
}


def _saves(per_topic=30, seed=1, authors=None):
    """Synthetic saves, each a rendered X post in one topic's words. `authors` maps a topic to the
    author ids that write in it, in turn; the rest are written by strangers."""
    rng = random.Random(seed)
    items = []
    for topic, words in TOPICS.items():
        writers = (authors or {}).get(topic, [])
        for n in range(per_topic):
            who = writers[n % len(writers)] if n < 2 * len(writers) else f"x:user:{topic}{n}"
            items.append((who, " ".join(rng.sample(words.split(), 5))))
    return items


def _words(topic):
    return set(TOPICS[topic].split())


def test_each_topic_holds_one_subject_and_the_same_saves_give_the_same_topics():
    items = _saves()
    out = saved_topics.topics(items, [])

    assert sorted(t["items"] for t in out) == [30, 30, 30, 30]
    assert all(any(set(t["words"]) <= _words(s) for s in TOPICS) for t in out)
    assert saved_topics.topics(items, []) == out


def test_a_person_is_placed_under_the_topic_holding_most_of_their_saves():
    # Ann wrote four crypto saves and one biology save, across two of her accounts; Bob two
    # security saves. Cal is followed and saved nothing, so no topic can hold him.
    items = _saves(authors={"crypto": ["x:user:ann"], "security": ["x:user:bob"]})
    items.append(("substack:ann", " ".join(TOPICS["crypto"].split()[:5])))
    items.append(("substack:ann", " ".join(TOPICS["biology"].split()[:5])))
    ranked = [Candidate("x:user:cal", name="Cal"),
              Candidate("x:user:bob", name=None, handle="bob", members=["x:user:bob"]),
              Candidate("x:user:ann", name="Ann", members=["x:user:ann", "substack:ann"])]

    placed = {p["name"]: t for t in saved_topics.topics(items, ranked) for p in t["people"]}

    assert set(placed) == {"Ann", "bob"}
    assert set(placed["Ann"]["words"]) <= _words("crypto")
    assert set(placed["bob"]["words"]) <= _words("security")


def test_a_topic_names_its_top_people_in_rank_order():
    writers = [f"x:user:w{i}" for i in range(8)]
    items = _saves(authors={"rl": writers})
    ranked = [Candidate(w, name=w, members=[w]) for w in reversed(writers)]

    rl = next(t for t in saved_topics.topics(items, ranked) if set(t["words"]) <= _words("rl"))

    assert [p["canonical_id"] for p in rl["people"]] == list(reversed(writers))[:5]


def test_an_authors_name_in_the_post_heading_is_not_a_topic_word():
    """An X post renders as frontmatter, then "# Name — date": the author's name is in every one
    of their saves, and would be the topic's top word."""
    names = ["Quist", "Moreau", "Okafor", "Lindqvist"]          # one author per topic
    items = [(who, f"---\nsource: x-bookmark\nauthor: \"@ann\"\n---\n\n"
                   f"# Annabel {names[i // 30]} — 2025-01-0{i % 9 + 1}\n\n{text}\n\n"
                   f"*[quoted tweet unavailable]*")
             for i, (who, text) in enumerate(_saves())]

    words = {w for t in saved_topics.topics(items, []) for w in t["words"]}

    assert not words & {"annabel", *(n.lower() for n in names), "source", "x-bookmark",
                         "quoted", "unavailable"}


def test_too_few_saves_give_no_topics():
    assert saved_topics.topics(_saves(per_topic=10), []) == []
