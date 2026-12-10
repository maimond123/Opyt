"""
pipeline/oracles/discovery/verdict.py — what discovery does with each candidate source. Pure: the
candidates and what `backlink` read about them in, verdicts out. The rule is one for every source
type: a Substack we are sure is theirs is added and pulled, a website of theirs is saved as a
link (`site` when it holds their writing, `also` when it is a project), the rest drop. Nothing is
asked about.

| candidate                                                                    | verdict |
|------------------------------------------------------------------------------|---------|
| already known (one of their profiles, an added source)                       | none    |
| redirects to a known source                                                  | merge   |
| a research profile (Scholar, arXiv author page, DBLP), declared              | also    |
| an ORCID, declared on one of their profiles or by a source that links back   | sure    |
| an X account declared on one of their profiles                               | sure    |
| an X account, a research profile or an ORCID otherwise                       | drop    |
| a GitHub account or repo                                                     | drop    |
| theirs: declared on one of their profiles, or one hop from a source that links back and itself links back, or linked from their posts and links back, or a Substack a site of theirs lists posts of whose owner is them | below |
|   ↳ a website (not served by Substack), its sample judged writing            | site    |
|   ↳ a website, its sample judged a project                                   | also    |
|   ↳ a website whose sample could not be read                                 | drop (next pass) |
|   ↳ otherwise (a Substack, on its own domain too)                            | sure    |
| otherwise                                                                    | drop    |

Their profiles are the profile pages the Oracle owns: the root (X bio, Substack profile, blog home,
ORCID record) and, at the links stage, every other X bio, Substack profile and ORCID record of
theirs. A blog's home page is one only as the root.

A link back is a link to one of `oracle_ids`: their profiles and the accounts those declare. Only
a declared X counts as theirs: a handle that appears inside a post is someone they mention.
A listed Substack (willmanidis.com's /writing lists minutes.substack.com's posts) needs no link
back: such Substacks often name no account. Its owner's name is the check instead. On 258 labeled
sites, every Substack listed twice or more by a site that is not one was the Oracle's exactly when
its owner carried their name (six were; Zvi's and Helen Toner's on 80000hours.org were not).

Reasons are plain, at most two, and name no pronoun the code cannot know.

A site that is not theirs and could not be read is dropped, however many of their posts link it.
Across nine real stores, such sites were news, journals and link shorteners (wsj.com five times, cell.com six times from one person,
science.org, lnkd.in): sites that refuse automated reads. OPYT could not pull one if it were added.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pipeline.oracles.discovery.backlink import Facts
from pipeline.platforms.source_classify import classify_source

MERGE, SURE, SITE, ALSO, DROP = "merge", "sure", "site", "also", "drop"

_RANK = {SURE: 0, SITE: 1, ALSO: 2, MERGE: 3, DROP: 4}


@dataclass(frozen=True)
class Candidate:
    key: str                  # canonical identity
    url: str                  # the page to read
    post_count: int = 0       # their own posts that link it
    declared: str = ""        # the reason one of their profiles names it ("in their X bio")
    via: str | None = None    # one hop: the key of the source of theirs that declares it
    listed: bool = False      # one hop: `via` lists its posts rather than declaring it


@dataclass(frozen=True)
class Verdict:
    key: str
    url: str
    source_type: str
    verdict: str
    reasons: tuple = ()
    post_count: int = 0


def _posts(n: int) -> str:
    return f"in {n} of their posts"


def same_person(owner: str, name: str) -> bool:
    """A listed Substack's owner name and the Oracle's display name → the same person.

    Measured pairs: "Will Manidis" / "Will Manidis" and "Lihong" / "Lihong | Freeport" and
    "James Gill" / "jamesgill" are; "Zvi Mowshowitz" / "Rob Wiblin" and "80,000 Hours" /
    "Rob Wiblin" are not. Every word of the shorter name must be in the longer, so a shared
    first name alone ("Will Smith" / "Will Manidis") is not enough."""
    a, b = (re.findall(r"[a-z0-9]+", (s or "").lower()) for s in (owner, name))
    if not a or not b:
        return False
    short, long = sorted((a, b), key=len)
    return "".join(a) == "".join(b) or all(w in long for w in short)


def theirs(c: Candidate, links_back: bool, f: Facts, name: str = "") -> bool:
    """The rule's "theirs" row. `f` is what was read about the candidate; `name` the Oracle's."""
    return (bool(c.declared) or (links_back and (c.via is not None or c.post_count > 0))
            or (c.listed and same_person(f.owner, name)))


def _one(c: Candidate, f: Facts, oracle_ids: frozenset, known: frozenset, name: str) -> Verdict:
    pl = classify_source(c.url)
    stype = "substack" if f.substack else pl.type if pl else "blog"
    back = f.links_to & oracle_ids
    links_back = bool(back)

    def out(verdict: str, *reasons: str) -> Verdict:
        return Verdict(c.key, c.url, stype, verdict, tuple(r for r in reasons if r)[:2],
                       c.post_count)

    declared_reason = c.declared or (f"listed on {c.via}" if c.via else "")
    if f.final_key and f.final_key in known:
        return out(MERGE)
    if stype == "scholar":
        return out(ALSO, c.key.split("/", 1)[0]) if c.declared or c.via else out(DROP)
    if stype == "orcid":
        return out(SURE, "their ORCID", declared_reason) if c.declared or c.via else out(DROP)
    if stype == "x":
        return out(SURE, declared_reason) if c.declared else out(DROP)
    if stype == "github":
        return out(DROP)
    if theirs(c, links_back, f, name):
        back_reason = ("links back to their X" if any(k.startswith("x.com/") for k in back)
                       else "links back to their other sources") if links_back else ""
        reasons = (declared_reason, c.post_count and _posts(c.post_count), back_reason)
        if stype == "blog":
            if f.writes is None:
                return out(DROP)
            return out(SITE, *reasons) if f.writes else out(ALSO, c.key.split("/", 1)[0])
        return out(SURE, *reasons)
    return out(DROP)


def judge(candidates: list[Candidate], facts: dict, *, oracle_ids: frozenset,
          known: frozenset, name: str = "") -> list[Verdict]:
    """Every candidate not already known → its verdict, sure first, then the most-linked, then by
    key. `facts` maps a key to what `backlink` read; a key with no entry was not read (unknown).
    `name` is the Oracle's display name, checked against a listed Substack's owner."""
    seen: set[str] = set()
    out = []
    for c in candidates:
        if c.key in known or c.key in seen:
            continue
        seen.add(c.key)
        out.append(_one(c, facts.get(c.key) or Facts(c.key), oracle_ids, known, name))
    return sorted(out, key=lambda v: (_RANK[v.verdict], -v.post_count, v.key))
