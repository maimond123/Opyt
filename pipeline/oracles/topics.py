"""
pipeline/oracles/topics.py — a scholar's or venue's subject selection.

Is this Oracle a research venue (`is_venue_id`), what its papers are about, counted per subject
(one free OpenAlex `group_by` call, fail-safe), and the subject filter the user chose, stored on
the Oracle's OpenAlex pair where the archives pull reads it.
"""

from __future__ import annotations

from pipeline.kb import schema
from pipeline.oracles import pairs
from pipeline.oracles import registry
from pipeline.platforms.papers import openalex


def is_venue_id(canonical_id: str) -> bool:
    """Is this cluster an OpenAlex source (a journal or preprint repository) rather than a person?

    The letter is the whole test, the same one `works_filter` routes on: OpenAlex prefixes an
    author id with `A` and a source id with `S`. No network, no store read."""
    return (canonical_id or "").startswith("openalex:S")


def has_topic_filter(conn, canonical_id: str) -> bool:
    """Has the user already narrowed this cluster's subjects? Fail-safe: an unreadable registry
    reads as not narrowed, so the warning fires. Warning twice costs a sentence; staying silent
    costs 97% of a venue."""
    try:
        openalex_id = _openalex_id(conn, canonical_id)
        return bool(openalex_id and registry.topic_filter_for(conn, canonical_id, openalex_id))
    except Exception:
        return False


# How many subjects a venue's list names one by one. A display bound and nothing else: the ones
# past this are reported as a number.
TOPIC_SHOW = 25


def topic_counts_for_id(openalex_id: str) -> dict | None:
    """The subject distribution behind one OpenAlex id: the list a user picks a venue's subjects
    from.

    `topics` is capped at `TOPIC_SHOW` for display and `more` states the remainder. A failure
    returns None, and the caller says the list could not be fetched.
    """

    try:
        topics = openalex.OpenAlexClient().topic_counts(openalex_id)
    except Exception:
        return None
    if not topics:
        return None

    shown = topics[:TOPIC_SHOW]
    return {
        "openalex_id": openalex_id,
        "total_works": sum(t["count"] for t in topics),
        "n_topics": len(topics),
        "topics": shown,
        "more": max(0, len(topics) - len(shown)),
    }


def scholar_topic_counts(conn, canonical_id: str) -> dict | None:
    """The distribution of an Oracle's papers by subject, or None when there is nothing to ask:
    no OpenAlex id on the cluster, or OpenAlex did not answer."""

    openalex_id = _openalex_id(conn, canonical_id)
    if not openalex_id:
        return None
    return topic_counts_for_id(openalex_id)


def _openalex_id(conn, canonical_id: str) -> str | None:
    """The cluster's OpenAlex id — an author (`A…`) or a venue source (`S…`) — read off the entity
    rows. No network, so a missing count never also costs the pull."""

    for m in (_oracle_members(conn, canonical_id) or []):
        pair = pairs.pair_from_member(m)
        if pair and pair[0] == "openalex":
            return pair[1]
    return None


def _oracle_members(conn, canonical_id: str):
    """The cluster's entity rows, in the shape `pair_from_member` reads. Empty on any failure."""
    try:
        return conn.execute(
            "SELECT entity_id, identity_links, profile FROM entities "
            "WHERE COALESCE(canonical_id, entity_id) = ?",
            (schema.current_canonical(conn, canonical_id),)).fetchall()
    except Exception:
        return []


def store_scholar_topics(conn, oracle_id: str, topics) -> str | None:
    """Persist the user's topic selection onto this Oracle's OpenAlex pair, and return it.

    Called before the pull, so the first backlog and every later refresh read one stored
    decision. Registers the pair first, since `set_topic_filter` only updates an existing row.

    An empty list clears the filter. Not calling this at all leaves it alone — which is what an
    ordinary top-up does, and why a top-up cannot quietly unfilter someone.
    """

    openalex_id = _openalex_id(conn, oracle_id)
    if not openalex_id:
        return None
    registry.upsert_source(conn, registry.SourceRow(oracle_id, "openalex", openalex_id))
    return registry.set_topic_filter(conn, oracle_id, openalex_id, topics)
