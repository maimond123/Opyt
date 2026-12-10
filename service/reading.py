"""
service/reading.py — one served read: run against an owner's export, capped, and counted.

Both ways in call these: the HTTP routes (`app.py`, a reader token) and the connector's tools
(`connector.py`, a Google account). The caps and the read meter live here once, so a read costs
the same either way and is counted the same.

Each read calls the function a local reader calls against a registered peer
(`pipeline.retrieval.reads.run_kb_search(..., kb=owner)` and its siblings), so within the caps
the answer equals that call made in-process.
"""
from __future__ import annotations

from pipeline.retrieval import notices, reads
from service import usage

# Responses are capped, not requests: one call can return everything. Every answer fits one
# client's tool result (`pipeline/answer_size.py`), and the store's reads cut it so: a search page
# is as many hits as fit, an opened text comes in parts (`LocalKB`). These caps bound one call's
# work. Measured on a library of 8,937 items: a search hit is about 2,500 characters (3,152 at
# most), so the 25 hits `K_MAX` allows are more than fit one answer.
K_MAX = 25
# How deep a search pages (`offset`): each page reruns the ranking down to its last hit, so the
# depth bounds one call's work. Ten pages of 25.
SEARCH_DEPTH_MAX = 250


def search(owner: str, reader: str, query: str, *, k: int = 8, offset: int | None = None,
           **filters) -> dict:
    """`run_kb_search` over `owner`'s export: one page of at most `K_MAX` hits, from `offset`.
    `filters` are its own keyword arguments (`tags`, `who`, `as_kb`, …).

    A caller that pages (the connector, an install reading a shared library) passes `offset`,
    and gets `next_offset` back. A caller that cannot page (an older install, `offset` None)
    gets the first page, without `next_offset`, told how to reach the others. An offset past
    `SEARCH_DEPTH_MAX` answers an error and is not counted."""
    size, start = min(k, K_MAX), offset or 0
    if not 0 <= start < SEARCH_DEPTH_MAX:
        return {"error": f"offset {start} is outside 0-{SEARCH_DEPTH_MAX - 1}. Pass 0, or the "
                         f"`next_offset` of the previous page; to reach other results, narrow "
                         f"the search (a person, dates, a source type)."}
    # The ranking runs no deeper than `SEARCH_DEPTH_MAX`, whatever the page asks.
    envelope = reads.run_kb_search(query, k=min(size, SEARCH_DEPTH_MAX - start), offset=start,
                                   kb=owner, **filters)
    nxt = envelope.pop("next_offset", None)
    if offset is not None and nxt is not None and nxt >= SEARCH_DEPTH_MAX:
        nxt = None
        envelope["notices"] = [_depth_notice(n, start) for n in envelope["notices"]]
    if offset is None:
        envelope["notices"] = [_unpaged_notice(n, asked=k) for n in envelope["notices"]]
    elif start or nxt is not None:
        envelope["next_offset"] = nxt
    return _counted(envelope, owner, reader, "search", results="hits")


def _depth_notice(notice: dict, start: int) -> dict:
    """The "results cut" notice of the page that reaches `SEARCH_DEPTH_MAX`: no next page."""
    if notice.get("code") != "results_truncated":
        return notice
    shown = notices.results_truncated(start, notice["showing"], notice["ranked"],
                                      notice["at_least"], None)["message"]
    return {**notice, "message": f"{shown} Search pages stop at {SEARCH_DEPTH_MAX}; narrow the "
                                 f"search (a person, dates, a source type) to reach the others."}


def _unpaged_notice(notice: dict, asked: int) -> dict:
    """The "results cut" notice for a caller that cannot page: the top of the ranking, and the
    sentence it was always given. It says this service's cap when fewer than `asked` came back
    (`K_MAX`, or as many as fit one answer), else "raise k"."""
    if notice.get("code") != "results_truncated":
        return notice
    shown = notice["showing"]
    n = notices.matched_phrase(notice["ranked"], notice["at_least"])
    if shown < asked:
        limit = (f"at most {K_MAX} per search" if shown >= K_MAX
                 else "as many results as fit one answer")
        message = (f"Showing the top {shown} of {n} that matched; this service returns {limit}. "
                   f"Narrow the search to reach the others.")
    else:
        message = (f"Showing the top {shown} of {n} items that matched; raise k to see more."
                   f"{notices.count_tail(notice['at_least'])}")
    return {**notice, "message": message}


def open_atom(owner: str, reader: str, atom_id: str, as_kb: str | None = None,
              offset: int = 0) -> dict:
    """One atom from `owner`'s export, with the part of its text from `offset` (`LocalKB`). An
    offset outside the text answers an error and is not counted."""
    envelope = reads.kb_open(atom_id, kb=owner, as_kb=as_kb, offset=offset)
    if offset and "error" in envelope:
        return envelope
    return _counted(envelope, owner, reader, "open")


def open_whole(owner: str, reader: str, atom_id: str) -> dict:
    """One atom from `owner`'s export with all of its raw text, counted as one read: what a
    reader-view page shows (`connector.reader_view`). A page is a document, not a tool answer, so
    it is not cut into parts."""
    return _counted(reads.kb_open(atom_id, kb=owner, offset=None), owner, reader, "open")


def aggregate(owner: str, reader: str, scope: dict | None = None,
              as_kb: str | None = None) -> dict:
    """The state-of-play skeleton over `owner`'s export: `search` with `count`, from the
    connector's tool and the `/search` route. Counted as `aggregate`."""
    # No cap: `kb_aggregate` is already bounded (tests/service/test_caps.py asserts it).
    # `sample` is deliberately not forwarded; it is a question about your own corpus.
    envelope = reads.kb_aggregate(scope=scope, kb=owner, as_kb=as_kb)
    return _counted(envelope, owner, reader, "aggregate")


def _counted(envelope: dict, owner: str, reader: str, tool: str,
             results: str | None = None) -> dict:
    """Count a served read on the meter and return its answer. `results` names the list whose
    emptiness makes it a zero-result read."""
    usage.record_usage(owner, reader, tool,
                       zero_results=results is not None and not envelope[results])
    return envelope
