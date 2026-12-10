"""Read one repository's resources from GitHub REST: the repository and its README. A rate-limit
refusal raises `GitHubRateLimited`; any other failed read reads as None.

Free API: 60 req/hr unauthenticated, 5000 req/hr with ``GITHUB_TOKEN``.
"""
from __future__ import annotations

import base64

import requests

from pipeline.credentials import get_credential
from pipeline.host_access import request as host_request
from pipeline.ingestion.utils import log

class GitHubReadFailed(Exception):
    """A GitHub read did not complete: the request failed or the body was not JSON. The single
    reads turn it into None."""


class GitHubRateLimited(GitHubReadFailed):
    """GitHub refused with a rate-limit 403.

    Raised, not returned as ``None``, so a caller can tell a refusal from a missing repository."""


# ── API helpers ──────────────────────────────────────────────────────────────

def api_headers(token: str | None) -> dict:
    """GitHub REST request headers, with the bearer token when there is one."""
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def gh_headers() -> dict:
    """Request headers for the REST reads here, with the user's token when one is stored."""
    return api_headers(get_credential("github"))


def _get_json(url: str, params: dict | None = None):
    """One GET's decoded JSON, or None when the resource does not exist (404). Raises
    `GitHubRateLimited` on a rate-limit 403 and `GitHubReadFailed` on any other failure."""
    try:
        resp = host_request(requests.get, url, headers=gh_headers(), params=params, timeout=15)
    except Exception as e:
        raise GitHubReadFailed(f"GitHub request failed: {e}") from e
    if resp.status_code == 404:
        return None
    if resp.status_code == 403 and "rate limit" in resp.text.lower():
        # The token is throughput, never capability: `onboard(start='github')` connects it.
        raise GitHubRateLimited(f"GitHub rate limit reached at {url}")
    if resp.status_code != 200:
        raise GitHubReadFailed(f"GitHub API {resp.status_code}: {url}")
    try:
        return resp.json()
    except ValueError as e:
        raise GitHubReadFailed(f"GitHub API returned a body that is not JSON: {url}") from e


def gh_get(url: str, params: dict | None = None):
    """One authenticated GET's decoded JSON; None on a 404 or any failure but a rate limit."""
    try:
        return _get_json(url, params)
    except GitHubRateLimited:
        raise                    # the refusal is the signal; the line below would erase it
    except GitHubReadFailed as e:
        log(f"  [warn] {e}")
        return None


def fetch_readme(owner: str, repo: str) -> str | None:
    """Fetch README content for a repo. Returns markdown text or None."""
    data = gh_get(f"https://api.github.com/repos/{owner}/{repo}/readme")
    if not data:
        return None
    content = data.get("content", "")
    encoding = data.get("encoding", "")
    if encoding == "base64" and content:
        try:
            return base64.b64decode(content).decode("utf-8", errors="replace")
        except Exception:
            pass
    return None
