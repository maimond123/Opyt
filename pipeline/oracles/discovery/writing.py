"""
pipeline/oracles/discovery/writing.py — whether a website of the Oracle's holds their writing or
is a project, from a sample of its own pages. Decisions over plain values; `site_sample` fetches
the sample. No model reads a page and no site gets a rule of its own.

Discovery's back-link check says a site is theirs. A product credits its maker the way a blog
does, so "theirs" alone let in 5,339 product, listing and directory pages as their writing
(2026-11-07). Websites are no longer pulled (2026-12-05): this decides only whether the agent is
told the site is where they write. Writing is published over time, in the writer's own words,
under their name; generated and commercial sites fail on exactly those points. On a sample of up
to `SAMPLE` listed pages, in order:

| test                                                                        | verdict |
|-----------------------------------------------------------------------------|---------|
| a declared path on a host not named after them, whose page does not link back | drop  |
| fewer than `SMALL` listed pages                                             | drop    |
| lines that recur on other pages with only names and numbers changed (template) | drop  |
| most pages declare a product or a job posting (a store)                      | drop    |
| most pages declare an organization, on a host not named after them and not mostly signed by them (company) | drop |
| most prose pages signed by two or more other people, host not named after them | drop  |
| a feed or a CMS post sitemap, and at least 3 prose pages                     | keep    |
| at least 3 distinct publish dates among dated prose pages, spread            | keep    |
| undated: 75% prose pages, or 50% on a site named after them that does not sell | keep  |
| otherwise                                                                    | drop    |

"Keep" means writing, "drop" means a project. A site listing fewer than `SMALL` pages is too
small to judge (David, 2026-12-05: the simplest rule).

Measured on 258 labeled sites: 84 of 96 writing sites kept, 3 of 97 others; on the 37 drawn after
the rule was frozen, 22 of 25 and 1 of 12. A site whose prose they mostly sign is theirs whatever it declares: WordPress
puts its publisher `Organization` on every page, and mobiledevmemo.com and mdm.co, Eric Seufert's
~1,300 posts, were dropped as a company until this. docs/plans/2026-11-16-source-writing-boundary.md
has the sets and the misses.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import dataclass

import trafilatura

from pipeline.platforms.identity_tokens import tokens_for
from pipeline.platforms.url_canon import host_of
from pipeline.platforms.web.article import _LD_JSON_RE, _asserted_publish_dates

SAMPLE = 20            # pages read to judge a site
SMALL = 10             # a listing this short is too small to judge
PROSE_WORDS = 100      # a prose page has this many words of its own prose
LINE_WORDS = 25        # a prose line is at least this long
TEMPLATE = 0.05        # every writing site measured 0.02 or less; generated catalogs 0.07-0.35

_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_END = re.compile(r"""[.!?…"”)。！？」』]\s*$""")
_NOT_PROSE = ("|", "-", "*", "#", "!", "[")
_CAPITAL = re.compile(r"\b[A-Z][\w'’\-]*\b")
_NUMBER = re.compile(r"\d[\d,.%$]*")
_URL_DATE = re.compile(r"/(19|20)\d\d/\d\d?/(\d\d?/)?")
_SELLS = re.compile(r"""href=["'][^"']*(checkout|/cart|stripe\.com|gumroad\.com|calendly\.com|kajabi"""
                    r"""|teachable\.com|thinkific|buy\.|/pricing|/enroll|/book-a-call|/apply-now)""", re.I)
_OG_TYPE = re.compile(r"""og:type["'][^>]*content=["']([^"']+)""", re.I)
_PRODUCT = frozenset({"product", "jobposting"})
_ORGANIZATION = frozenset({"organization", "corporation", "softwareapplication", "webapplication",
                           "mobileapplication", "localbusiness", "financialservice", "onlinestore",
                           "store", "service", "medicalbusiness", "professionalservice"})


def _words(line: str) -> int:
    """Words in a line; CJK text has no spaces, so two characters count as one word."""
    return len(line.split()) + len(_CJK.findall(line)) // 2


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _mask(sentence: str) -> str:
    return re.sub(r"\s+", " ", _CAPITAL.sub("X", _NUMBER.sub("#", sentence))).lower().strip()


def _top_types(html: str) -> set:
    """What the page declares itself to be: the top-level JSON-LD types, never ones nested inside
    (an investment firm's `FinancialService` carries an `Offer`; it is not a product page)."""
    out = set()
    for block in _LD_JSON_RE.findall(html or ""):
        try:
            root = json.loads(block.strip())
        except ValueError:
            continue
        for node in (root if isinstance(root, list) else [root]):
            if not isinstance(node, dict):
                continue
            for item in [node] + [g for g in node.get("@graph", []) if isinstance(g, dict)]:
                kind = item.get("@type")
                out.update(t.lower() for t in ([kind] if isinstance(kind, str) else kind or [])
                           if isinstance(t, str))
    return out


def _ld_authors(html: str) -> list:
    out = []

    def walk(node):
        if isinstance(node, dict):
            author = node.get("author")
            for a in (author if isinstance(author, list) else [author]):
                if isinstance(a, dict) and a.get("name"):
                    out.append(str(a["name"]))
                elif isinstance(a, str):
                    out.append(a)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    for block in _LD_JSON_RE.findall(html or ""):
        try:
            walk(json.loads(block.strip()))
        except ValueError:
            continue
    return out


def page_signals(url: str, html: str) -> dict:
    """One sampled page → what the judgement needs, as plain JSON (the walk's cursor carries it).
    Lines are kept as digests: the cursor never holds the page's text."""
    text = trafilatura.extract(html, include_links=False, include_images=False) or ""
    meta = trafilatura.metadata.extract_metadata(html)
    lines, sentences = [], []
    for raw in (re.sub(r"\s+", " ", x).strip() for x in text.split("\n")):
        if not raw:
            continue
        prose = _words(raw) >= LINE_WORDS and not raw.startswith(_NOT_PROSE) and bool(_END.search(raw))
        lines.append([_digest(raw), _words(raw) if prose else 0])
        if _words(raw) >= 8 and not raw.startswith(_NOT_PROSE):
            for s in re.split(r"(?<=[.!?])\s+", raw):
                if _words(s) >= 8:
                    sentences.append([_digest(_mask(s)), _digest(s)])
    types = _top_types(html)
    og = _OG_TYPE.search(html or "")
    asserted = sorted(set(_asserted_publish_dates(html)))
    dated = _URL_DATE.search(url or "")
    return {
        "url": url, "lines": lines, "sentences": sentences,
        "product": bool(types & _PRODUCT) or bool(og and og.group(1).strip().lower() == "product"),
        "organization": bool(types & _ORGANIZATION),
        "sells": bool(_SELLS.search(html or "")),
        "date": (asserted[0][:10] if asserted else "") or (dated.group(0) if dated else ""),
        "bylines": sorted({b.strip() for b in [meta.author if meta else None] + _ld_authors(html) if b}),
    }


def named_after(site_url: str, name: str | None) -> bool:
    """The site's first host label carries the Oracle's name: their own publication, whoever signs
    its posts (`a16zcrypto.com` for a16z crypto, `guzey.com` for Alexey Guzey)."""
    label = (host_of(site_url).split(".") or [""])[0].lower()
    joined = re.sub(r"[^a-z0-9]", "", (name or "").lower())
    if joined and (joined in label or (len(label) >= 4 and label in joined)):
        return True
    return any(t in label for t in tokens_for("https://x.invalid", name))


def _own_prose(pages: list[dict]) -> list[int]:
    """Per page, the prose words in lines no earlier sampled page carried: a text repeated across
    pages (generated listings, a chapter quoted by its lecture page) earns credit once."""
    seen, out = set(), []
    for p in pages:
        n = 0
        for digest, words in p["lines"]:
            if digest not in seen:
                seen.add(digest)
                n += words
        out.append(n)
    return out


def _template_share(pages: list[dict]) -> float:
    """Sentences whose masked form recurs on another page while the sentence itself does not:
    the same skeleton with other names and numbers. Identical boilerplate does not count."""
    raw = collections.Counter(r for p in pages for r in {r for _m, r in p["sentences"]})
    masked = collections.Counter(m for p in pages for m in {m for m, r in p["sentences"] if raw[r] == 1})
    total = sum(len(p["sentences"]) for p in pages)
    templated = sum(1 for p in pages for m, r in p["sentences"] if raw[r] == 1 and masked[m] >= 2)
    return templated / total if total else 0.0


@dataclass(frozen=True)
class Verdict:
    keep: bool
    reason: str


def measure(pages: list[dict]) -> dict:
    """The sampled pages' signals → the few numbers the decision reads: per page its own prose
    words and what it declares, and the site's template share."""
    return {"template": _template_share(pages),
            "pages": [{"url": p["url"], "prose": w, "product": p["product"], "organization": p["organization"],
                       "sells": p["sells"], "date": p["date"], "bylines": p["bylines"]}
                      for p, w in zip(pages, _own_prose(pages))]}


def judge(site_url: str, pages: list[dict], **site) -> Verdict:
    """The sampled pages' signals → whether the source is the Oracle's writing (see `decide`)."""
    return decide(site_url, measure(pages), **site)


def decide(site_url: str, m: dict, *, listed: int, name: str | None, feed: bool, typed: bool,
           scoped: bool, links_back: bool) -> Verdict:
    """`measure`'s numbers → the verdict, in the order of the module's table. `listed` is how many
    pages the site lists; `typed` that a CMS sitemap named its posts; `scoped` that the source is
    a declared path; `links_back` that its page links one of the Oracle's accounts."""
    pages = m["pages"]
    if not pages:
        return Verdict(False, "no readable pages")
    own = named_after(site_url, name)
    if scoped and not own and not links_back:
        return Verdict(False, "a path on someone else's site that does not link back")
    if listed < SMALL:
        return Verdict(False, "too small to judge")
    n = len(pages)
    prose = [p for p in pages if p["prose"] >= PROSE_WORDS and not p["product"]]
    if m["template"] >= TEMPLATE:
        return Verdict(False, "generated pages")
    if sum(p["product"] for p in pages) * 2 > n:
        return Verdict(False, "a store")
    tokens = tokens_for("https://x.invalid", name)
    signed = [p for p in prose if any(t in b.lower() for b in p["bylines"] for t in tokens)]
    if not own and len(signed) * 2 <= len(prose) and sum(p["organization"] for p in pages) * 2 > n:
        return Verdict(False, "a company's site")
    foreign = [p for p in prose if p["bylines"] and not any(t in b.lower() for b in p["bylines"] for t in tokens)]
    others = {b.lower() for p in foreign for b in p["bylines"]}
    if not own and len(foreign) * 2 > len(prose) and len(others) >= 2:
        return Verdict(False, "written by other people")
    if (feed or typed) and len(prose) >= 3:
        return Verdict(True, "a feed and prose")
    dated = [p["date"] for p in prose if p["date"]]
    if len(set(dated)) >= 3 and len(set(dated)) * 2 >= len(dated):
        return Verdict(True, "prose published over time")
    if n >= SMALL:
        share = len(prose) / n
        if share >= 0.75:
            return Verdict(True, "mostly prose")
        if own and share >= 0.5 and sum(p["sells"] for p in pages) * 2 <= n:
            return Verdict(True, "their own site, mostly prose")
    return Verdict(False, "no sign of writing")
