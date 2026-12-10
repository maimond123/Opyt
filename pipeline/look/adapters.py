"""
pipeline/look/adapters.py — the registry: which sources `look` searches, built once
per call. The contract they meet is `source_search.Adapter`; each source's mapping to
`Candidate`s lives in its own module.
"""

from __future__ import annotations

from pipeline.look.arxiv_candidates import ArxivAdapter
from pipeline.look.github_candidates import GitHubAdapter
from pipeline.look.openalex_candidates import OpenAlexAdapter
from pipeline.look.source_search import Adapter
from pipeline.look.substack_candidates import SubstackAdapter
from pipeline.look.x_candidates import XAdapter


def adapters() -> dict[str, Adapter]:
    return {a.slug: a for a in (ArxivAdapter(), GitHubAdapter(), OpenAlexAdapter(), XAdapter(),
                                SubstackAdapter())}
