"""Behavior pins for the GitHub REST read helper `fetch_readme`. Network is stubbed at
``requests.get``.
These freeze today's output, bugs included, so a pure move that changes it fails here. Three
behaviors were fixed on purpose; their rows assert the refusal."""
from __future__ import annotations

import base64

import pytest

from pipeline.platforms.github import api as gh


class _Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


@pytest.fixture()
def calls(monkeypatch):
    """Record every GET (url, params snapshot, headers, timeout)."""
    log: list[dict] = []
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return log


def _serve(monkeypatch, calls, responses):
    """Serve ``responses`` in order (an Exception instance is raised); record each request."""
    queue = list(responses)

    def fake_get(url, **kw):
        calls.append({"url": url, "params": dict(kw.get("params") or {}),
                      "headers": dict(kw.get("headers") or {}), "timeout": kw.get("timeout")})
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(gh.requests, "get", fake_get)


def _gets(calls):
    return [c for c in calls if "url" in c]



class _BadJson(_Resp):
    def json(self):
        raise ValueError("not json")


def test_fetch_readme_non_json_200_is_none(monkeypatch, calls):
    # B18
    _serve(monkeypatch, calls, [_BadJson()])
    assert gh.fetch_readme("o", "r") is None




# ── _fetch_readme ────────────────────────────────────────────────────────────

def _b64(s: bytes) -> str:
    return base64.b64encode(s).decode()


def test_fetch_readme_decodes_base64(monkeypatch, calls):
    _serve(monkeypatch, calls, [_Resp(payload={"content": _b64("# Hi\nbody".encode()),
                                               "encoding": "base64"})])
    assert gh.fetch_readme("o", "r") == "# Hi\nbody"
    assert _gets(calls)[0]["url"] == "https://api.github.com/repos/o/r/readme"


def test_fetch_readme_decodes_github_wrapped_base64(monkeypatch, calls):
    # GitHub wraps the base64 payload with newlines; b64decode's non-validating mode skips them.
    raw = _b64(b"line one\nline two\n" * 10)
    wrapped = "\n".join(raw[i:i + 60] for i in range(0, len(raw), 60))
    _serve(monkeypatch, calls, [_Resp(payload={"content": wrapped, "encoding": "base64"})])
    assert gh.fetch_readme("o", "r") == "line one\nline two\n" * 10


def test_fetch_readme_invalid_utf8_is_replaced(monkeypatch, calls):
    _serve(monkeypatch, calls, [_Resp(payload={"content": _b64(b"ok \xff end"), "encoding": "base64"})])
    assert gh.fetch_readme("o", "r") == "ok � end"


@pytest.mark.parametrize("payload", [
    {"content": "aGk=", "encoding": "utf-8"},        # non-base64 encoding
    {"content": "", "encoding": "base64"},           # empty content
    {"encoding": "base64"},                          # no content key
    {"content": "aGk="},                             # no encoding key
    {"content": "a", "encoding": "base64"},          # undecodable base64 (bad padding)
])
def test_fetch_readme_unusable_payload_is_none(monkeypatch, calls, payload):
    _serve(monkeypatch, calls, [_Resp(payload=payload)])
    assert gh.fetch_readme("o", "r") is None


def test_fetch_readme_404_is_none(monkeypatch, calls):
    _serve(monkeypatch, calls, [_Resp(status=404)])
    assert gh.fetch_readme("o", "r") is None


def test_fetch_readme_rate_limit_raises(monkeypatch, calls):
    _serve(monkeypatch, calls, [_Resp(status=403, text="rate limit exceeded")])
    with pytest.raises(gh.GitHubRateLimited):
        gh.fetch_readme("o", "r")


