"""
pipeline/look/github_candidates.py — GitHub as a `look` source: repository search
(`pipeline/platforms/github/search.py`) mapped to `Candidate`s.
"""

from __future__ import annotations

from datetime import datetime

from pipeline.platforms.github.search import GitHubApiClient, search_since
from pipeline.look.candidates import MAX_SUMMARY_CHARS, Candidate


class GitHubAdapter:
    """GitHub repos created since the window's first day whose name or description holds the
    name (`created:>DATE`), sorted by stars, since the window already selects on recency. Stars
    reorder, never exclude: no minimum-star gate.
    """
    slug = "github"

    def __init__(self, client=None):
        self._client = client

    def _get_client(self):
        if self._client is None:
            self._client = GitHubApiClient()
        return self._client

    @property
    def min_interval_s(self) -> float:
        """The gap between searches that keeps inside GitHub's limit on `/search/repositories`:
        10 a minute without a token (6 s), 30 with one (2 s). A token buys only throughput."""
        return 2.0 if self._get_client().token else 6.0

    def available(self) -> bool:
        """Always: `github_client` carries its own breaker on github.com and refuses inside
        `search`, which the loop records as an error."""
        return True

    def search(self, query: str, *, since: datetime | None, now: datetime, limit: int = 25,
               context=()) -> list[Candidate]:
        del now, context  # GitHub windows only on the lower created-date bound.
        rows = search_since(self._get_client, query, since=since, limit=limit)
        out = []
        for r in rows or []:
            full = r.get("full_name")
            if not full:
                continue
            out.append(Candidate(
                candidate_id=f"repo:{full}",
                source="github",
                kind="repo",
                title=full,
                url=r.get("html_url") or f"https://github.com/{full}",
                published=r.get("created_at"),
                summary=(r.get("description") or "")[:MAX_SUMMARY_CHARS],
                # Key names follow the payload contract, not GitHub's field names (`language`
                # means a natural language elsewhere). Pinned by tests/kb/test_payload_key_names.py.
                payload={"stars": r.get("stars"), "code_language": r.get("language"),
                         "source_tags": r.get("topics") or [],
                         "archived": bool(r.get("archived"))}))
        return out
