"""
pipeline/look/candidates.py — `Candidate`, what a source adapter returns for one find.

`look` shows candidates and never stores them: a find enters the library only when the user saves
it with `hopper`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# How much of a source's own description a candidate carries as its summary. The sources return
# the whole text; each adapter cuts it to this when it builds the `Candidate`.
MAX_SUMMARY_CHARS = 2000


@dataclass
class Candidate:
    """One artifact found by one search. `candidate_id` is the dedup identity: a real external id,
    so the same find from two spellings is shown once.

    `source` is the finder; `kind` is the atom kind it would be saved as. `kind` is
    per-candidate and has no default, so an adapter that forgets it fails at construction.
    """
    candidate_id: str
    source: str
    kind: str                          # atom kind: 'paper' | 'repo' | 'x' | 'substack' — see above
    title: str
    url: str
    published: str | None = None       # the artifact's own date (ISO)
    summary: str = ""
    payload: dict = field(default_factory=dict)
