"""
pipeline/oracles/discovery/site_sample.py — read a sample of one website's own pages: what
`writing` judges, and the Substack posts those pages link (`backlink.substack_posts`).

Discovery reads it once, when a website of the Oracle's is found; the site is then saved as a
link, never walked (2026-12-05). The listing is the site's sitemap, else its feed, else its home
page's links (`discover.fetch_sitemap_urls`, which reads only a CMS's posts children when it names
them). A declared path (`a16z.com/disclosures`) is listed under that path only.

A sampled page that is gone, refuses the read (401, 403, 451: willmanidis.com has a password
page), or that robots.txt closes is left out: it says nothing about the site. A page that failed
to answer counts as a failure, and a sample whose every page failed is no sample (None), so a
network outage is not read as a site with nothing on it.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests

from pipeline import robots
from pipeline.host_access import request
from pipeline.ingestion.utils import log
from pipeline.oracles.discovery import backlink
from pipeline.oracles.discovery import writing
from pipeline.platforms.browser import render
from pipeline.platforms.web import discover

_UNREADABLE = (401, 403, 404, 410, 451)
_BROWSER = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


@dataclass(frozen=True)
class Sample:
    listed: int                                   # pages the site lists
    typed: bool                                   # a CMS sitemap named its posts children
    pages: list = field(default_factory=list)     # `writing.page_signals` of each page read
    posts: dict = field(default_factory=dict)     # publication home → post slugs its pages link
    urls: list = field(default_factory=list)      # the pages read


def read(url: str) -> Sample | None:
    """List the site and read up to `writing.SAMPLE` of its pages, chosen at random but the same
    each time for the same site. None when pages were listed and every read failed."""
    scope = urlsplit(url).path.rstrip("/")
    entries = [e for e in discover.fetch_sitemap_urls(url)
               if not scope or urlsplit(e["url"]).path.startswith(scope)]
    listing = list(dict.fromkeys(e["url"] for e in entries))
    chosen = random.Random(url).sample(listing, min(writing.SAMPLE, len(listing)))
    pages, posts, read_urls, failed = [], defaultdict(set), [], 0
    for page_url in chosen:
        try:
            response = request(requests.get, page_url, timeout=20, headers={"User-Agent": _BROWSER})
        except robots.Disallowed:
            continue
        except Exception as e:                     # one page never ends the sample
            log(f"  [site_sample] {page_url}: {type(e).__name__}: {e}")
            failed += 1
            continue
        if response.status_code in _UNREADABLE:
            continue
        if response.status_code != 200:
            failed += 1
            continue
        html = render.filled(response.text, str(response.url)) or ""
        pages.append(writing.page_signals(page_url, html))
        read_urls.append(page_url)
        for home, slugs in backlink.substack_posts(html, page_url).items():
            posts[home] |= set(slugs)
    if failed and not pages:
        return None
    return Sample(len(listing), any(e.get("typed") for e in entries), pages,
                  {home: sorted(slugs) for home, slugs in posts.items()}, read_urls)
