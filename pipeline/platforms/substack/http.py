"""Substack's HTTP reads: as the signed-in subscriber (managed session cookies), or anonymously.

The policy every Substack request shares lives here once: how each kind of read identifies
itself, the session cookie header, which hosts honor that cookie, and the retry for Substack's
intermittent Cloudflare 403. Callers choose authenticated or anonymous; a read that does not need
the session must not spend it.

The two kinds identify themselves differently, and each one consistently:

  anonymous   curl's own TLS and the honest OPYT user agent. A public read has no browser to be.
  signed in   the session cookie a browser holds, so the read looks like that browser: a current
              Chrome TLS fingerprint, with the user agent and client hints curl_cffi derives from
              the same target (`_signed_in`).

A pinned old fingerprint is the failure to avoid: on 2026-11-16 `chrome120` was refused on 9 of 15
publication reads while current Chrome and plain curl were each answered 15 of 15.
"""

import re
import time

from pipeline.host_access import request as host_request
from pipeline.platforms.browser.cookies import build_cookie_header
from pipeline.platforms.substack.contracts import SubstackPublicReadError

USER_AGENT = "Mozilla/5.0 (compatible; OPYT/1.0)"

_URL_HOST_RE = re.compile(r"https?://([^/:]+)", re.I)

_SESSION_COOKIE_HOST = re.compile(r"^(?:[^./]+\.)?substack\.com$", re.I)


def session_cookie_applies(base: str) -> bool:
    """Whether this publication's host honors the `substack.sid` session cookie.

    `build_cookie_header` applies no domain scoping, so the session goes wherever it is pointed;
    only `substack.com` and its subdomains accept it. The local saved source's
    `authenticated_body` composes this with whether a session was sent.
    """
    m = _URL_HOST_RE.match((base or "").strip())
    return bool(m and _SESSION_COOKIE_HOST.match(m.group(1)))


def _signed_in(cookies: dict, headers: dict) -> dict:
    """The request options that make a signed-in read look like the browser whose cookie it
    carries: the impersonation target and the headers to send with the caller's own.

    `chrome` is curl_cffi's newest Chrome target, so the fingerprint moves forward with every
    upgrade instead of aging in place. No User-Agent of OPYT's: curl_cffi then sends the one, and
    the client hints, that match the target."""
    return {"impersonate": "chrome",
            "headers": {**headers, "Cookie": build_cookie_header(cookies)}}


def authed_get(url: str, cookies: dict, *, params: dict | None = None,
               headers: dict | None = None):
    """One GET as the logged-in subscriber; the response, unread. Every signed-in Substack read
    goes out through here, so it identifies itself the same way."""
    # Optional transport: import-only callers do not require it.
    from curl_cffi import requests as cffi_requests
    return host_request(cffi_requests.get, url, params=params, timeout=30,
                        **_signed_in(cookies, headers or {}))


def authed_get_json(url: str, params: dict, cookies: dict):
    """GET as the logged-in subscriber. Used for the following list."""
    resp = authed_get(url, cookies, params=params, headers={"Accept": "application/json"})
    resp.raise_for_status()
    return resp.json()


def authed_get_json_retry(url: str, params: dict, cookies: dict, *, referer: str,
                           retries: int = 4, backoff: float = 2.0):
    """Authed GET with retry for Substack's intermittent Cloudflare 403. Raises the last error if
    every attempt fails — the caller decides the fail-safe.

    `referer` is the page a browser would have been on when it made this request, and it is a
    parameter because the two callers are on different hosts: the saved list is read from
    `substack.com/saved`, a post body from that publication's own site. Sending the reader's
    referer to a publication host would be a cross-site referer no real browser produces.
    """
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = authed_get(url, cookies, params=params,
                              headers={"Accept": "application/json", "Referer": referer})
            if resp.status_code == 200 and resp.text.strip():
                return resp.json()
            last = RuntimeError(f"HTTP {resp.status_code}")  # Cloudflare 403 / empty body
        except Exception as e:
            last = e
        time.sleep(backoff * (attempt + 1))
    raise last or RuntimeError("authed fetch failed after retries")


def public_get(url: str, params: dict, *, referer: str | None = None, timeout: float = 30):
    """One anonymous GET of a public Substack JSON route; the response, unread. Every anonymous
    Substack read goes out through here, so it identifies itself the same way. Raises on a
    transport failure (no answer at all)."""
    # Optional transport: import-only callers do not require it.
    from curl_cffi import requests as cffi_requests
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if referer:
        headers["Referer"] = referer
    return host_request(cffi_requests.get, url, params=params, headers=headers, timeout=timeout)


def public_get_json(url: str, params: dict, *, referer: str | None = None,
                    retries: int = 3, backoff: float = 12.0):
    """GET a public Substack JSON route with no cookie at all, so the read does not spend the
    session's share of the Cloudflare 403 window. No impersonation: see the module docstring.

    Cloudflare's challenge on a publication's own host comes in bursts: a host answers a couple of
    reads and then refuses every request for about half a minute. So the read waits out that
    window and tries again before it calls the publication unreadable. Raises the last refusal if
    every attempt fails — the caller decides the fail-safe.
    """
    last: Exception | None = None
    for attempt in range(retries):
        resp = public_get(url, params, referer=referer)
        if resp.status_code == 200 and resp.text.strip():
            return resp.json()
        last = SubstackPublicReadError(f"HTTP {resp.status_code} from {url}")
        if attempt < retries - 1:
            time.sleep(backoff * (attempt + 1))
    raise last or SubstackPublicReadError(f"HTTP 0 from {url}")
