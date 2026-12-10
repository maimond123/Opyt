"""
pipeline/retrieval/local.py — LocalKB: the reads over one SQLite store.

The store is your own (opened writable, so the idempotent DDL can run and a never-ingested store
answers empty rather than "no such table") or a file peer (opened read-only by
`peers.open_peer`). `reads.open_store` picks which and hands this class the open connection; the
served counterpart is `served.ServedKB`, and both meet `reads.KnowledgeBase`.

Retrieval + data only, no model — the host model reasons over what these return. Opening a paper
on your own store reads its full text into the response (`kb/paper_text.py`), and opening an X
post's link the store lacks reads the post and its thread from X (`kb/ingest_x.py`); the store is
never written.

Every answer here fits one client's tool result (`answer_size`): a search is one page of hits from
`offset`, and an opened text longer than one part comes in parts from `offset`. Both are cut here,
where every read of a SQLite store passes, so this computer and the sharing service cut the same
way.
"""
from __future__ import annotations

from pipeline import answer_size
from pipeline.kb import ingest_x, link_router, paper_text, schema, site_links
from pipeline.retrieval import cards, notices
from pipeline.retrieval import corpus_census as census
from pipeline.retrieval.engine import json_obj, search_atoms
from pipeline.retrieval.filters import (
    applied_filters,
    candidate_atom_ids,
    date_bound,
    entry_mode_clause,
    filter_costs,
    in_clause,
    slug_tags,
)
from pipeline.retrieval.peers import LOCAL_KB
from pipeline.retrieval.who import author_ids

# The `entry_mode`s whose atoms rank an author in `top_entities`. An allow-list, so a new mode is
# excluded by default; `author_referenced` is left out because a linked post is evidence the
# saved post cites, not a sign the user reads its author.
_RANKS_AUTHORS: tuple[str, ...] = ("user-saved", "oracle-footprint")


class LocalKB:
    """One open SQLite store, and the name the envelope calls it.

    `name` is the label every `kb` field carries back (already `as_kb`-relabelled by
    `reads.open_store`)."""

    def __init__(self, conn, name: str, label: str | None):
        self.conn = conn
        self.name = name
        self.label = label

    def close(self) -> None:
        self.conn.close()

    def search(self, query: str | None, *, tags=None, what_kind=None, source_type=None,
               who_id=None, who=None, date_from=None, date_to=None, entry_mode=None,
               k: int = 8, offset: int = 0) -> dict:
        """The search over this store — see `reads.run_kb_search` for the envelope. One page:
        the ranking runs to `offset + k` and the hits from `offset` are kept, as many as fit
        `answer_size.BUDGET`. A keyword score does not depend on how deep the run goes, so
        consecutive pages continue one ranking."""
        conn, kb_name = self.conn, self.name
        slugs = slug_tags(tags)
        d_from = date_bound(date_from, end=False)
        d_to = date_bound(date_to, end=True)
        who_id, resolved = author_ids(conn, who, who_id)
        # The default scope is HUMAN_ATTESTED: an older library's topic finds stay stored, unsearched.
        scope = list(schema.HUMAN_ATTESTED) if entry_mode is None else entry_mode
        run = search_atoms(conn, query, tags=slugs,
                           what_kind=what_kind, source_type=source_type, entry_mode=scope,
                           who_id=who_id, date_from=d_from, date_to=d_to, k=offset + k)
        applied = applied_filters(slugs, what_kind, source_type, who_id, d_from, d_to, entry_mode)
        # `scope`, not `entry_mode`, or every cost is computed over the wrong population.
        costs = filter_costs(conn, tags=slugs, what_kind=what_kind,
                             source_type=source_type, who_id=who_id,
                             date_from=d_from, date_to=d_to, entry_mode=scope)
        if entry_mode is None:
            # The default scope is no filter the caller can drop: nothing outside it is searched.
            costs.pop("entry_mode", None)
        facts = notices.gather_facts(conn, slugs)
        insights = notices.insights(run.hits, resolved=resolved, filter_cost=costs,
                                    corpus_newest=facts.corpus_newest)
        told = notices.query_notices(run, facts, tags=tags, who=who, resolved=resolved,
                                     filter_cost=costs, applied=applied,
                                     kb_name=kb_name, kb_label=self.label)
        out = {"hits": [cards.hit_card(h, kb_name) for h in run.hits], "notices": told,
               "insights": insights, "trace": notices.trace(run, applied, kb_name)}
        if kb_name == LOCAL_KB and (sites := site_links.writes_at(conn, out["hits"])):
            out["writes_at"] = sites
        return _one_page(out, offset, run.ranked, run.pool_saturated)

    def open_atom(self, atom_id: str, query: str | None = None,
                  offset: int | None = 0) -> dict:
        """Open one atom of this store — see `reads.kb_open`. A text longer than one part comes
        in parts from `offset` (`_in_parts`); None returns the whole text, for a reader-view page,
        which is a document and not a tool answer."""
        return _in_parts(self._open(atom_id, query), offset)

    def _open(self, atom_id: str, query: str | None) -> dict:
        """The atom with its whole text."""
        conn, kb_name = self.conn, self.name
        # LEFT so an atom with no author entity row still opens; the name only labels `cite`.
        sel = ("SELECT a.atom_id, a.source_type, a.what_kind, a.who_id, a.when_ts, a.when_precision, "
               "a.source_url, a.description, a.payload, e.name AS _who_name "
               "FROM atoms a LEFT JOIN entities e ON e.entity_id = a.who_id WHERE a.atom_id=?")
        row = conn.execute(sel, (atom_id,)).fetchone()
        own = kb_name == LOCAL_KB          # full text is read on your own store only
        tid = link_router.parse_tweet_id(atom_id) if row is None else None
        if tid:                            # an X post's link opens the store's copy of the post
            row = conn.execute(sel, (f"x:{tid}",)).fetchone()
        elif row is None and own and (alias := paper_text.record_id(conn, atom_id)):
            row = conn.execute(sel, (alias,)).fetchone()     # a paper's URL or other id
        if row is None:
            try:
                if tid:                    # one this store lacks is read from X now
                    live = ingest_x.open_unstored(atom_id, tid) if own else None
                else:
                    live = site_links.open_link(conn, atom_id, query) if own else None
                    live = live or (paper_text.open_unstored(atom_id) if own else None)
            except Exception:
                live = None       # a page or paper we could not read live is simply not found
            return {**live, "kb": kb_name} if live else {
                "atom_id": atom_id, "kb": kb_name, "error": "not found"}
        raw = schema.read_body(conn, row["atom_id"])
        payload = json_obj(row["payload"])   # same decode as a search hit, via the same helper
        body_state = payload.pop("body_state", None)
        body_basis = payload.pop("body_basis", None)
        papers = None
        try:
            if own and row["source_type"] == "paper":
                # The record holds the abstract; the full text is read now and never stored. An
                # older record may hold the whole text already.
                if raw is not None and body_state != "complete" and (text := paper_text.of_record(row)):
                    raw += paper_text.section(text)
                    body_state = "complete"
            elif own:
                papers = paper_text.linked(conn, row["atom_id"], raw) or None
        except Exception:
            pass          # an open must return the body we hold, whatever the paper read did
        out = {
            "atom_id": row["atom_id"],
            "kb": kb_name,                            # which store this body came from
            "source_type": row["source_type"],
            "what_kind": row["what_kind"],
            "who_id": row["who_id"],
            "when_ts": row["when_ts"],
            "when_precision": row["when_precision"],
            "source_url": row["source_url"],          # the live pointer (re-fetch for the freshest)
            # The same pre-rendered link a hit carries.
            "cite": cards.cite(row["source_url"], row["_who_name"], row["source_type"], row["when_ts"]),
            "description": row["description"],
            # Ahead of `raw`, so it is read before the text it qualifies.
            "body_state": body_state,   # "partial" → do not present raw as the whole thing
            "body_basis": body_basis,
            "raw": raw,                               # the stored snapshot — assert from this
            "raw_available": raw is not None,
            "payload": payload,                       # source-shaped extras, verbatim
        }
        if papers:
            out["papers"] = papers                    # the post's papers, each opened by its id
        return out

    def aggregate(self, scope: dict, sample: int = 0) -> dict:
        """The aggregate over this store — see `reads.kb_aggregate`."""
        conn, kb_name = self.conn, self.name
        tags = slug_tags(scope.get("tags"))
        what_kind = scope.get("what_kind")
        source_type = scope.get("source_type")
        who = scope.get("who")
        who_id, resolved = author_ids(conn, who, scope.get("who_id"))
        told = notices.who_notices(who, resolved, kb_name=kb_name, kb_label=self.label)
        # Only when `who` was passed, as on a search: an empty list means it matched nobody.
        who_key = {} if resolved is None else {"resolved_who": resolved}
        d_from = date_bound(scope.get("date_from"), end=False)
        d_to = date_bound(scope.get("date_to"), end=True)
        cand = candidate_atom_ids(conn, tags, what_kind, source_type, who_id, d_from, d_to,
                                  entry_mode=scope.get("entry_mode"))
        if cand is not None and not cand:
            return {"scope": scope, "kb": kb_name, "total": 0,
                    "notices": [*told, {"code": "scope_matched_nothing",
                                        "message": "No atoms match this scope."}], **who_key}
        frag, params = in_clause(cand, "a")
        base = "FROM atoms a WHERE 1=1" + frag

        total = conn.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
        by_kind = {(r[0] or "?"): r[1] for r in conn.execute(
            f"SELECT a.what_kind, COUNT(*) {base} GROUP BY a.what_kind", params)}
        by_source = {(r[0] or "?"): r[1] for r in conn.execute(
            f"SELECT a.source_type, COUNT(*) {base} GROUP BY a.source_type", params)}
        # Counted off `oracles`, the record of who the user confirmed.
        trusted = conn.execute(
            f"SELECT COUNT(*) FROM atoms a "
            f"JOIN entities e ON e.entity_id = a.who_id "
            f"JOIN (SELECT DISTINCT head FROM ({schema.ROSTER_HEADS_SQL})) o "
            f"ON o.head = COALESCE(e.canonical_id, e.entity_id) "
            f"WHERE 1=1{frag}", params).fetchone()[0]
        # Who the user reads: their own saves and their Oracles' posts, never a post one of those
        # links to (docs/plans/2026-12-07-linked-posts-dont-rank-authors.md).
        modes = list(_RANKS_AUTHORS)
        entities = [{"who_id": r[0], "count": r[1]} for r in conn.execute(
            f"SELECT a.who_id, COUNT(*) c {base} AND {entry_mode_clause(modes)} "
            f"GROUP BY a.who_id ORDER BY c DESC LIMIT 15", [*params, *modes])]
        top = [{"atom_id": r[0], "description": r[1], "who_id": r[2], "when_ts": r[3]}
               for r in conn.execute(
                   f"SELECT a.atom_id, a.description, a.who_id, a.when_ts {base} "
                   f"ORDER BY a.when_ts DESC LIMIT 12", params)]
        # `recent_descriptions` is what is new, not a census; the census is a separate draw.
        spread = census.corpus_sample(conn, sample, frag, params)

        return {
            "scope": scope,
            "kb": kb_name,                     # which store these counts describe
            "notices": told,                   # same shape as search's, so a host reads one channel
            "total": total,
            "by_what_kind": by_kind,
            "by_source_type": by_source,
            "trusted_atoms": trusted,          # atoms whose author is a confirmed Oracle
            "top_entities": entities,
            "recent_descriptions": top,        # mechanical cards; open() to ground any claim
            **({"corpus_sample": spread} if spread else {}),
            **who_key,
        }


def _in_parts(answer: dict, offset: int | None) -> dict:
    """`answer` with the part of its `raw` from `offset` (`answer_size.text_part`): unchanged when
    the text fits whole or `offset` is None. A paged answer leads with its `part` sentence and
    `body_state`, so a model reads that it holds part of the text before the text itself."""
    raw = answer.get("raw")
    if offset is None or not isinstance(raw, str):
        return answer
    part = answer_size.text_part(raw, offset)
    if not part:
        return answer
    if "error" in part:
        return {"atom_id": answer.get("atom_id"), "error": part["error"]}
    rest = {key: value for key, value in answer.items() if key not in part}
    return {"part": part.pop("part"), "body_state": part.pop("body_state"), **rest, **part}


def _one_page(out: dict, offset: int, ranked: int, at_least: bool) -> dict:
    """The search answer from `offset`, shortened to `answer_size.BUDGET`, with `next_offset`
    while more ranked and a `results_truncated` notice when the page shows less than matched.
    `next_offset` and the notice ride a first page only when more matched, as before paging."""
    out["hits"] = out["hits"][offset:]
    told = out["notices"]
    # Where the engine's list places it: before `weak_match`, which closes the notices.
    at = next((i for i, n in enumerate(told) if n.get("code") == "weak_match"), len(told))

    def placed(shown: int, nxt: int | None) -> list[dict]:
        cut = notices.results_truncated(offset, shown, ranked, at_least, nxt)
        return [*told[:at], cut, *told[at:]]

    # Measured with a notice in place, so the one written after the cut still fits.
    out["notices"] = placed(len(out["hits"]), offset + len(out["hits"]))
    shown = answer_size.shorten(out, "hits")
    nxt = offset + shown if shown and ranked > offset + shown else None
    out["notices"] = placed(shown, nxt) if ranked > offset + shown else told
    if offset or nxt is not None:
        out["next_offset"] = nxt
    return out
