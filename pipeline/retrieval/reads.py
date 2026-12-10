"""
pipeline/retrieval/reads.py — the read entry points: search, open, aggregate.

`aggregate` is no tool of its own: it is what `search(count=True)` answers (`check_search_args`),
and the sharing service's `/search` route with `count`.

Retrieval + data only, no model — the host model reasons over what these return.

All three take `kb=`: omitted (or "me") is the local store; any other name is a registered peer
(`peers.py`), either an export file opened read-only or a knowledge base served over HTTPS
(`served.ServedKB`). Both return the same envelope, so `engine.py` never learns a store can be
foreign.

Each read is four steps: check the arguments that can refuse, open the knowledge base `kb=` names
(`open_store`, which returns a `KnowledgeBase`), answer, close. A name this install cannot read
answers in the read's normal envelope with a `kb_unknown` notice instead of raising.
"""
from __future__ import annotations

from typing import Protocol

from pipeline.kb import schema
from pipeline.retrieval import notices, peers
from pipeline.retrieval.filters import date_bound
from pipeline.retrieval.local import LocalKB
from pipeline.retrieval.peers import LOCAL_KB
from pipeline.retrieval.served import ServedKB


class KnowledgeBase(Protocol):
    """What a read needs from a knowledge base, local (`local.LocalKB`) or served
    (`served.ServedKB`)."""

    def search(self, query: str | None, **call) -> dict: ...
    def open_atom(self, atom_id: str, query: str | None = None,
                  offset: int | None = 0) -> dict: ...
    def aggregate(self, scope: dict, sample: int = 0) -> dict: ...
    def close(self) -> None: ...


def _label_as(kb_name: str, as_kb: str | None) -> str:
    """What the envelope calls the store that answered. `kb=` routed; `as_kb` only relabels, so a
    served peer's opaque key comes back under the reader's own name for it.

    `as_kb == LOCAL_KB` is refused: it is untrusted input, and downstream `kb_name == LOCAL_KB`
    checks mean "my own store" (e.g. `open` reads a paper's full text live only there)."""
    return as_kb if as_kb and as_kb != LOCAL_KB else kb_name


def _known_peers() -> list[str]:
    """The registered peers' names, for the `kb_unknown` notice."""
    return [p["name"] for p in peers.list_peers()]


def _served_row(kb: str | None) -> dict | None:
    """The peer row for `kb` if it names a served (https) peer; None for the local store, a file
    peer, or an unregistered name. A local search never touches the registry."""
    if kb in (None, LOCAL_KB):
        return None
    row = peers.get(kb)
    if row and peers.is_remote(row["location"]):
        return row
    return None


def open_local(kb: str | None, as_kb: str | None = None) -> LocalKB:
    """The `LocalKB` a `kb=` argument names.

    `None`/"me" is the local store, opened writable. Any other name is a file peer, opened
    read-only by `peers.open_peer` (invariant I3); served peers are routed before this. Raises
    `PeerUnavailable`, which the reads below turn into an empty envelope."""
    if kb is None or kb == LOCAL_KB:
        conn, name, label = schema.connect(), LOCAL_KB, None
    else:
        conn, label = peers.open_peer(kb)
        name = kb
    # The store is chosen; `as_kb` is only what to call it.
    return LocalKB(conn, _label_as(name, as_kb), label)


def open_store(kb: str | None, as_kb: str | None = None) -> KnowledgeBase:
    """The knowledge base `kb=` names: a served peer over HTTP, else a SQLite store. Raises
    `PeerUnavailable` for a name this install cannot read."""
    row = _served_row(kb)
    if row is not None:
        return ServedKB(row)
    return open_local(kb, as_kb)


# The refusal of a search that names nothing to rank by: one sentence, said as an argument error.
def check_entry_mode(entry_mode: str | list[str] | None) -> None:
    """Raises `ValueError` naming the modes a search takes when `entry_mode` names another. Only
    the human-attested modes are searched: an older library's topic finds
    (`entry_mode='frontier'`) stay stored, outside search (ruled 2026-12-07)."""
    modes = [entry_mode] if isinstance(entry_mode, str) else list(entry_mode or [])
    if other := [m for m in modes if m not in schema.HUMAN_ATTESTED]:
        raise ValueError(f"entry_mode takes {', '.join(map(repr, schema.HUMAN_ATTESTED))}; "
                         f"not {', '.join(map(repr, other))}. Finds from a followed topic are no "
                         f"longer searched, since topics were retired.")


NO_QUERY = ("Pass `query` to search by words, `date_from` (and `date_to`) for the newest items "
            "in a date range, or count=True to count what the filters match.")


def check_search_args(query: str | None, count: bool, sample: int) -> None:
    """A `search` call is one of two reads: count=True is `kb_aggregate` (counts over every
    match), else `run_kb_search` (the top `k` hits for `query`, or the newest in a date range).
    Raises `ValueError` naming the fix when the call mixes the two modes' arguments; the filters
    belong to both. A ranked call with nothing to rank by is `run_kb_search`'s own refusal
    (`NO_QUERY`), so the service's search route makes it too.

    `k` is not checked: it is defaulted, so a count call cannot be told from one that set it, and
    a count ignores it."""
    if count and query and query.strip():
        raise ValueError("count=True counts every item the filters match and takes no `query`. "
                         "Drop `query` to count, or drop `count` to rank items by it.")
    if not count and sample:
        raise ValueError("`sample` goes with count=True: it adds a spread of item descriptions "
                         "to the counts. Add count=True, or drop `sample`.")


def run_kb_search(query: str | None, tags: list[str] | None = None, what_kind: str | None = None,
                  source_type: str | None = None, who_id: str | list[str] | None = None,
                  who: str | None = None, date_from: str | None = None,
                  date_to: str | None = None, entry_mode: str | list[str] | None = None,
                  k: int = 8, offset: int = 0, kb: str | None = None,
                  as_kb: str | None = None) -> dict:
    """Keyword retrieval over atoms → `{hits, notices, insights, trace}`.

    `hits` are ranked routing cards (an excerpt of the body + pointer), never a content claim —
    the host `open()`s an atom to assert what it says. `notices` are finished sentences meant to
    be repeated verbatim (filters, resolution, truncation); `insights` are values describing the
    evidence (author/source/topic distributions, date span, filter cost); `trace` is values
    describing what the engine did (candidates, ranked, pool_saturated). Only `notices` is recited.

    `entry_mode` absent searches every HUMAN_ATTESTED mode; given, it narrows to those modes,
    and a mode outside HUMAN_ATTESTED raises `ValueError` (`check_entry_mode`).

    `who` (handle/URL, resolved via `resolve_who`) and `who_id` (exact) both restrict authorship
    and union when both are given; an unresolvable `who` matches nothing rather than widening.

    With no `query` (None or blank) the hits are the newest atoms by publication date, newest
    first, under the same filters: "what is new" is a date range with no query. That needs a date
    bound, so a call with neither a query nor one raises `ValueError` (`NO_QUERY`).

    `date_from`/`date_to` bound the atom's own date, inclusive; a malformed bound raises
    `ValueError` (see `date_bound`). An undated atom is excluded and counted in
    `undated_excluded`; a year-precision atom is included if its year overlaps the window.

    `payload` is returned verbatim, never filtered on (its keys are source-specific).

    One page: up to `k` hits from `offset`, as many as fit one answer (`answer_size.BUDGET`),
    with `next_offset` where the next page starts while more matched (`local._one_page`).

    `kb` picks the knowledge base (omitted or "me" is your own); every hit carries its `kb`.
    `as_kb` relabels that store in the envelope only (see `_label_as`)."""
    # Checked before anything opens: a malformed bound, or nothing to rank by, fails as an
    # argument error, on a served peer too (its service would otherwise answer 400 and read as an
    # unreachable store).
    bounds = (date_bound(date_from, end=False), date_bound(date_to, end=True))
    check_entry_mode(entry_mode)
    query = query if query and query.strip() else None
    if query is None and not any(bounds):
        raise ValueError(NO_QUERY)
    try:
        store = open_store(kb, as_kb)
        try:
            return store.search(query, tags=tags, what_kind=what_kind, source_type=source_type,
                                who_id=who_id, who=who, date_from=date_from, date_to=date_to,
                                entry_mode=entry_mode, k=k, offset=offset)
        finally:
            store.close()
    except peers.PeerUnavailable as e:
        # The normal envelope shape, empty; a dead service answers like a missing file.
        return {"hits": [], "notices": [notices.kb_unknown(kb, e, _known_peers())],
                "insights": {},
                "trace": {"kb": kb}}


def kb_open(atom_id: str, kb: str | None = None, as_kb: str | None = None,
            query: str | None = None, offset: int | None = 0) -> dict:
    """Follow an atom's pointer. Returns the raw snapshot text + live `source_url` so the host
    asserts from the source, not a description. An unknown atom returns an error dict.
    `body_state` is the last check before a stub could be quoted as the whole article.

    `kb` must be the value the hit card carried: an atom id is scoped to its store.

    `as_kb` renames the store in the returned dict and nowhere else — see `_label_as`.

    On your own store, an id that is no atom may be a website where an Oracle writes, or a page on
    it, read now (`site_links.open_link`); `query` picks that site's posts by address.

    A text longer than one part (`answer_size.TEXT_PART`) comes in parts from `offset`, each
    answer saying which part it is first; None returns the whole text (`local._in_parts`)."""
    try:
        store = open_store(kb, as_kb)
        try:
            return store.open_atom(atom_id, query=query, offset=offset)
        finally:
            store.close()
    except peers.PeerUnavailable as e:
        # The same sentence `search` gives, listing the names that do resolve.
        return {"atom_id": atom_id, "kb": kb,
                "error": notices.kb_unknown(kb, e, _known_peers())["message"]}


def kb_aggregate(scope: dict | None = None, kb: str | None = None,
                 as_kb: str | None = None, sample: int = 0) -> dict:
    """A pure-SQL state-of-play skeleton for a dossier: counts by kind/source, trust coverage,
    author distribution, and recent atom descriptions. The host drafts from this, then `open()`s
    pivotal atoms to ground each claim in raw text. `scope` filters like search:
    {tags, what_kind, source_type, who, who_id, date_from, date_to, entry_mode} (same date-bound
    semantics). Every atom counts when `entry_mode` is absent, an older library's topic finds
    included: this is what the library holds, and what `share` says it would upload.
    There is deliberately no topic list: `source_tags` are captured labels, not a taxonomy.

    `who` resolves with search's resolver (`who.author_ids`) and the answer carries
    `resolved_who` and search's who notices. `kb` picks the store (omitted or "me" is your own);
    `as_kb` relabels it (see `_label_as`).

    `sample` > 0 adds `corpus_sample` (see `corpus_census.py`): a breadth-first spread of that
    many descriptions for the host to name subjects from. Off by default; it is the one expensive
    key."""
    scope = scope or {}
    date_bound(scope.get("date_from"), end=False)
    date_bound(scope.get("date_to"), end=True)
    try:
        store = open_store(kb, as_kb)
        try:
            return store.aggregate(scope, sample)
        finally:
            store.close()
    except peers.PeerUnavailable as e:
        return {"scope": scope, "kb": kb, "total": 0,
                "notices": [notices.kb_unknown(kb, e, _known_peers())]}
