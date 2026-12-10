"""
pipeline/oracles/discovery/backlink.py — what one candidate source says about itself: whom it
links, where it redirects, whether it publishes, and which accounts it declares. Discovery's
precision step: a candidate counts when it links back to the Oracle.

| candidate                                   | read                                                    |
|---------------------------------------------|---------------------------------------------------------|
| a Substack, by subdomain or custom domain   | `/api/v1/publication/users/ranked` → `public_profile`: `twitterAccount`, `userLinks` |
| any other site                              | its home page: `<a href>`, the URL it redirects to, an RSS/Atom `<link rel=alternate>`, the writing pages it links (`WRITING`); a page served by Substack also gets the Substack read |

A site of theirs may keep its writing on a Substack that links none of their accounts:
willmanidis.com lists minutes.substack.com's posts on /writing, and that Substack names no X.
`listed_on` reads such a site's writing pages for the Substacks whose posts they list; the flow
calls it only for a site already theirs, and `verdict` asks that the Substack's owner be them.

A fetch that fails gives `reached=False`, which `verdict` reads as unknown, never as "does not link
back". The parsers are pure and take what was fetched; `facts_for` is the only network entry.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from pipeline.host_access import request as host_request
from pipeline.platforms.browser import render
from pipeline.ingestion.utils import log
from pipeline.platforms.source_classify import classify_source
from pipeline.platforms.url_canon import canonical_identity
from pipeline.platforms.url_canon import parse_url

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; OPYT/1.0)"}
_FEED_TYPES = ("application/rss+xml", "application/atom+xml", "application/feed+json")

# A home-page link whose last path segment is one of these is a page listing their writing.
WRITING = frozenset({"writing", "blog", "essays"})
# A Substack counts as listed when the writing pages link this many of its posts: one link is a
# citation (dwarkesh.com links Scott Alexander's), a list of posts is a home.
LISTED_POSTS = 2
_SUBSTACK_POST_RE = re.compile(r"^https?://(?:([a-z0-9-]+)\.substack\.com/p/|open\.substack\.com/pub/"
                               r"([a-z0-9-]+)/p/)([^/?#]+)", re.I)
# Substack's post address on a custom domain (www.neweconomies.co/p/…). Whether the host is a
# Substack, and whose, is the candidate's own read; most hosts using /p/ for another reason fail
# the owner check there.
_CUSTOM_POST_RE = re.compile(r"^https?://([a-z0-9.-]+\.[a-z]{2,})/p/([^/?#]+)", re.I)
# A site whose listed posts are mostly its own pages again is mirroring itself to a Substack
# (freeportmarkets.com: 8 of 10 freeportlogbook posts are its own logbook pages). Real listings
# measured 0 of 11, 0 of 6, 0 of 3, and 3 of 8 (thinkhuman.com cross-posts a few).
MIRROR = 0.5


@dataclass(frozen=True)
class Facts:
    key: str                                       # the candidate's canonical identity
    reached: bool = False                          # False: nothing could be read (unknown)
    links_to: frozenset = frozenset()              # canonical identities it links or names
    final_key: Optional[str] = None                # where its home redirected, if elsewhere
    has_feed: Optional[bool] = None                # publishes posts; None = could not tell
    declared: tuple = field(default_factory=tuple)  # accounts it declares as its own (one hop)
    writing: tuple = field(default_factory=tuple)   # its own pages that list writing (`WRITING`)
    home_posts: dict = field(default_factory=dict)  # publication home → post slugs its home links
    owner: str = ""                                 # a Substack's owner's name
    listed: tuple = ()                              # Substacks its pages list (`listed_on`, `site_sample`)
    substack: bool = False                          # a custom domain Substack serves
    writes: Optional[bool] = None                   # a website's sample judged writing; None = not judged


def _ids(urls) -> frozenset:
    return frozenset(c for c in (canonical_identity(u) for u in urls if u) if c)


def _final(key: str, final_url: str | None) -> str | None:
    final = canonical_identity(final_url or "") if final_url else None
    return final if final and final != key else None


# ── parsers (pure) ───────────────────────────────────────────────────────────────

def facts_from_substack_profile(key: str, data: dict, final_url: str | None = None) -> Facts:
    """A Substack author's `public_profile` → facts. The X account and every `userLinks` entry
    are both what it links and what it declares."""
    tw = (data or {}).get("twitterAccount") or {}
    urls = [f"https://x.com/{tw['screen_name']}"] if tw.get("screen_name") else []
    urls += [(link or {}).get("url") for link in (data or {}).get("userLinks") or []]
    urls = [u for u in urls if u]
    return Facts(key, True, _ids(urls), _final(key, final_url), True, tuple(urls),
                 owner=str((data or {}).get("name") or ""))


def facts_from_html(key: str, html: str, final_url: str | None = None) -> Facts:
    """A home page → facts: every absolute `<a href>` it carries, and whether it advertises a
    feed. A home page declares nothing for the one-hop rule: its links are only evidence.

    An advertised feed means it publishes; no advertised feed means unknown, not "publishes
    nothing". Measured: chrisbarber.co and sonnetx.github.io, both personal sites with
    writing, carry no feed tag, the same as the projects pavlovslist.com and slashquiz.org."""
    soup = BeautifulSoup(html or "", "html.parser")
    hrefs = [a["href"] for a in soup.find_all("a", href=True)
             if a["href"].lower().startswith(("http://", "https://"))]
    feed = any((link.get("type") or "").lower() in _FEED_TYPES
               for link in soup.find_all("link", href=True)
               if "alternate" in [r.lower() for r in (link.get("rel") or [])])
    base = final_url or f"https://{key}"
    return Facts(key, True, _ids(hrefs), _final(key, final_url), True if feed else None, (),
                 tuple(writing_pages(soup, base)), substack_posts(html, base))


def writing_pages(soup: BeautifulSoup, base: str) -> list[str]:
    """The home page's links to its own writing pages (/writing, /blog/, /essays), in order."""
    host, out = urlparse(base).netloc.removeprefix("www."), []
    for a in soup.find_all("a", href=True):
        url = urljoin(base, a["href"]).split("#")[0]
        parts = urlparse(url)
        if (parts.netloc.removeprefix("www.") == host and url not in out
                and parts.path.strip("/").rsplit("/", 1)[-1].lower() in WRITING):
            out.append(url)
    return out


def substack_posts(html: str, url: str) -> dict:
    """One page (its html and address) → `{publication home URL: [post slugs it links]}`. A page
    Substack serves links its own publication's posts and its recommendations, so it lists
    nothing; a link to the page's own host is the site's own page."""
    if served_by_substack(html):
        return {}
    host, posts = urlparse(url).netloc.lower().removeprefix("www."), defaultdict(set)
    for a in BeautifulSoup(html or "", "html.parser").find_all("a", href=True):
        if m := _SUBSTACK_POST_RE.match(a["href"]):
            posts[f"https://{(m.group(1) or m.group(2)).lower()}.substack.com"].add(m.group(3))
        elif (m := _CUSTOM_POST_RE.match(a["href"])) and m.group(1).lower().removeprefix("www.") not in (
                host, "substack.com", "open.substack.com"):
            posts[f"https://{m.group(1).lower()}"].add(m.group(2))
    return {home: sorted(slugs) for home, slugs in posts.items()}


def _slug(url: str) -> str:
    return urlparse(url).path.rstrip("/").rsplit("/", 1)[-1].removesuffix(".html").lower()


def listed(posts: dict, own: list = ()) -> tuple:
    """`{home: slugs}` gathered over a site's pages → the publications it lists `LISTED_POSTS` or
    more posts of, leaving out a mirror: one whose posts are mostly the site's own pages
    (`own`, their addresses) again."""
    mine = {_slug(u) for u in own}
    return tuple(home for home, slugs in sorted(posts.items())
                 if len(set(slugs)) >= LISTED_POSTS
                 and len(set(slugs) & mine) <= MIRROR * len(set(slugs)))


def listed_publications(pages: list[tuple[str, str]], home: dict | None = None) -> tuple:
    """Writing pages, `(url, html)`, and what the home page links (`Facts.home_posts`) → the
    publications they list."""
    merged = defaultdict(list, {k: list(v) for k, v in (home or {}).items()})
    for url, html in pages:
        for home, slugs in substack_posts(html, url).items():
            merged[home] += slugs
    return listed(merged)


def served_by_substack(html: str) -> bool:
    """A custom-domain page Substack serves carries its CDN in the markup."""
    return "substackcdn.com" in (html or "")


# ── fetchers (doing) ─────────────────────────────────────────────────────────────

def _get(url: str, timeout: int = 15):
    """One GET, following redirects → the response whatever its status, or None when nothing
    answered (a network error or a timeout)."""
    try:
        return host_request(requests.get, url, timeout=timeout, allow_redirects=True,
                            headers=_HEADERS)
    except requests.RequestException:
        return None


def _ok(resp) -> bool:
    return resp is not None and resp.status_code == 200


def fetch_page(url: str, timeout: int = 12) -> tuple[str | None, str | None, bool]:
    """A page's `(html, final_url, answered)`: the html only on a 200; `answered` False when
    nothing answered at all."""
    resp = _get(url, timeout)
    if not _ok(resp):
        return None, None, resp is not None
    final = getattr(resp, "url", None) or url
    return render.filled(resp.text, final), final, True


def _substack_read(publication_url: str) -> tuple[dict | None, str | None, bool]:
    """`(owner's public_profile, the URL the publication's API answered from, answered)`."""
    parsed = parse_url(publication_url)
    if parsed is None:
        return None, None, False
    ranked = _get(f"https://{parsed.netloc}/api/v1/publication/users/ranked?public=true")
    try:
        users = ranked.json() if _ok(ranked) else []
    except ValueError:
        users = []
    handle = next((str(u["handle"]) for u in users or [] if (u or {}).get("handle")), None)
    if not handle:
        return None, None, ranked is not None
    resp = _get(f"https://substack.com/api/v1/user/{handle}/public_profile", timeout=20)
    try:
        data = resp.json() if _ok(resp) else None
    except ValueError:
        data = None
    answered = getattr(ranked, "url", None)
    final = f"https://{urlparse(answered).netloc}" if answered else None
    return (data if isinstance(data, dict) else None), final, resp is not None


def substack_profile(publication_url: str) -> tuple[dict | None, str | None]:
    """A publication's owner's `public_profile`, and the URL its API answered from (a subdomain
    that moved to a custom domain answers from there). `(None, None)` when it cannot be read.

    The top-ranked author is taken as the owner; `public_profile` is the public route, not the
    Cloudflare-hostile subscriber-lists API."""
    data, final, _answered = _substack_read(publication_url)
    return (data, final) if data else (None, None)


def listed_on(f: Facts) -> tuple:
    """A site of theirs → the publications its home page and writing pages list (the writing
    pages read here). A page that fails adds nothing."""
    return listed_publications([(url, fetch_page(url)[0] or "") for url in f.writing], f.home_posts)


def facts_for(key: str, url: str) -> Facts:
    """Read one candidate. Never raises.

    | read                                            | facts                         |
    |-------------------------------------------------|-------------------------------|
    | answered 200                                    | what it says                  |
    | answered with a refusal or a miss (403, 404, …) | reached, links nothing        |
    | nothing answered (network error, timeout)       | unknown                       |

    A refusal is an answer: news sites refuse a bot (nytimes, bloomberg, ft),
    and reading them as unknown would ask the user about every newspaper an Oracle cites."""
    pl = classify_source(url)
    try:
        if pl is not None and pl.type == "substack":
            data, final, answered = _substack_read(url)
            return (facts_from_substack_profile(key, data, final) if data else
                    Facts(key, answered))
        html, final, answered = fetch_page(url)
        if html is None:
            return Facts(key, answered)
        page = facts_from_html(key, html, final)
        if not served_by_substack(html):
            return page
        data, _ = substack_profile(final or url)
        if not data:
            return page
        sub = facts_from_substack_profile(key, data, final)
        return Facts(key, True, page.links_to | sub.links_to, page.final_key, True, sub.declared,
                     owner=sub.owner, substack=True)
    except Exception as e:                      # one candidate never ends the pass
        log(f"  [backlink] {key}: {type(e).__name__}: {e}")
        return Facts(key)

