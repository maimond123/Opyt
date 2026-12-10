"""link_discovery — the blog/website URL funnel, proven fully offline (no network, no model).

  • classify_url — structure DROPs confident junk; every other owned link is kept.
  • union dedup — a post in both sitemap and hub collapses to one entry; baseline wins (via=None).
  • provenance — hub-sourced entries carry via = the hub page (→ discovered_via edge); baseline None.
  • external candidates survive classify_url (auto-attribute follows external links).
"""
from __future__ import annotations

import pytest

from pipeline.platforms.web import discover as ing
from pipeline.platforms.web import links as web_links
from pipeline.kb import link_discovery as ld


# ── classify_url tiers ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("url,expected", [
    # drop — assets / feeds
    ("https://eugeneyan.com/assets/logo.png", "drop"),
    ("https://eugeneyan.com/style.css", "drop"),
    ("https://eugeneyan.com/feed.xml", "drop"),
    ("https://eugeneyan.com/paper.pdf", "drop"),                 # pdf routing parked → drop
    # drop — nav / mailto / bare homepage
    ("https://eugeneyan.com/about/", "drop"),
    ("https://eugeneyan.com/tags/llm/", "drop"),
    ("mailto:hi@eugeneyan.com", "drop"),
    ("https://eugeneyan.com/", "drop"),
    ("https://someexternal.com", "drop"),                        # bare external homepage
    # keep — dated path, post/section segment, or a marker-less slug structure cannot reject
    ("https://sebastianraschka.com/blog/2024/llm-course.html", "keep"),
    ("https://eugeneyan.com/writing/llm-patterns/", "keep"),
    ("https://newsletter.pragmaticengineer.com/p/scaling-stripe", "keep"),
    ("https://zeroknowledge.fm/the-groth16-episode", "keep"),
    ("https://huyenchip.com/index.php/some-flat-slug", "keep"),
    ("https://chrisbarber.co/resonance", "keep"),          # his whole blog lives at flat slugs
])
def test_classify_url_tiers(url, expected):
    assert ld.classify_url(url) == expected


def test_classify_drop_beats_a_post_marker_on_mixed_path():
    # /blog/ looks like a post section, but /tags/ is nav — a tag index must DROP.
    assert ld.classify_url("https://site.com/blog/tags/crypto/") == "drop"


def test_external_article_candidate_survives_classify():
    # An external post (author's guest essay elsewhere) is NOT dropped for being off-domain —
    # auto-attribute follows external links; only structure (not domain) can drop.
    assert ld.classify_url("https://othersite.com/2024/03/guest-essay") == "keep"
    assert ld.classify_url("https://othersite.com/some-flat-essay-slug") == "keep"


# ── is_nav_path: whole-SEGMENT stop-words, not substring prefixes (the willcb.com bug) ──────────

@pytest.mark.parametrize("path,is_nav", [
    # real nav / feed / admin / asset segments still drop
    ("/feed", True), ("/feed/", True), ("/feed.xml", True), ("/feeds/", True), ("/rss", True),
    ("/about/", True), ("/tags/", True), ("/tag/llm/", True), ("/search/", True),
    ("/page/2", True), ("/robots.txt", True), ("/wp-admin/x", True), ("/blog/tags/x/", True),
    # slugs that merely START with a stop-word must NOT be dropped (the bug)
    ("/feedback-loops/", False),        # 'feed' must NOT eat 'feedback-loops'
    ("/tags-and-tricks/", False),       # 'tags' is a whole segment; this slug is not it
    ("/searching/", False),             # 'search' must NOT eat 'searching'
    ("/authoritative/", False),         # 'author' must NOT eat 'authoritative'
    ("/node.js-guide/", False),         # '.js' must NOT eat 'node.js-guide'
    ("/mypage/2", False),               # '/page/\\d' must NOT eat '/mypage/2'
    ("/2024/03/my-post/", False),
])
def test_is_nav_path_whole_segment(path, is_nav):
    assert ing.is_nav_path(path) is is_nav


def test_classify_url_stopword_prefix_slug_survives():
    # End-to-end: the exact willcb.com casualty — a real post whose slug starts with 'feed'.
    assert ld.classify_url("https://willcb.com/blog/feedback-loops/") == "keep"
    assert ld.classify_url("https://site.com/feedback-loops/") == "keep"            # NOT dropped


# ── the selection the blog walk makes over what it fetched ─────────────────────

def _select(base, baseline, hub, indexes=(), author_name=None):
    """What the blog walk keeps (`archive/blog.py`, its select phase): the baseline, then the
    hub links `select_hub_urls` admits."""
    baseline = [{**e, "via": None, "source": "sitemap"} for e in baseline]
    return baseline + ld.select_hub_urls(base.rstrip("/"), baseline, hub, list(indexes),
                                         author_name=author_name)


# ── union dedup + provenance ────────────────────────────────────────────────────

def test_union_dedup_baseline_wins():
    # Same post appears in BOTH sitemap and hub → one entry, from the baseline (via=None). The
    # hub's other link is a new candidate that IS added.
    out = _select("https://eugeneyan.com", baseline=[{"url": "https://eugeneyan.com/writing/patterns/", "lastmod": "2024-01-01"}], hub=[
            {"url": "https://eugeneyan.com/writing/patterns/", "anchor": "Patterns", "via": "https://eugeneyan.com/"},
            {"url": "https://eugeneyan.com/writing/evals/", "anchor": "Evals", "via": "https://eugeneyan.com/"},
        ], author_name="Eugene Yan")

    by_url = {e["url"]: e for e in out}
    assert len(out) == 2                                        # dup collapsed, not duplicated
    base = by_url["https://eugeneyan.com/writing/patterns/"]
    assert base["via"] is None and base["source"] == "sitemap"  # baseline wins the dup
    extra = by_url["https://eugeneyan.com/writing/evals/"]
    assert extra["source"] == "hub" and extra["via"] == "https://eugeneyan.com/"


def test_canon_strips_tracking_keeps_identity():
    # Tracking params (utm_*, fbclid, …) are noise → stripped; a real identity param (?p=123) stays.
    from pipeline.kb.ingest_blog import canon_post_url
    assert (canon_post_url("https://zeroknowledge.fm/zksummit14/?utm_source=rss&utm_medium=rss")
            == canon_post_url("https://zeroknowledge.fm/zksummit14/"))
    assert canon_post_url("https://wp.example.com/?p=123") == "blog:wp.example.com?p=123"
    assert canon_post_url("https://x.com/a?fbclid=zz&p=5") == "blog:x.com/a?p=5"


def test_union_dedup_ignores_tracking_params():
    # The exact bug the live dry-run caught: RSS baseline carries `?utm_*`, the hub link is clean.
    # They must collapse to ONE entry (baseline wins), not fetch/store the post twice.
    out = _select("https://zeroknowledge.fm", baseline=[{"url": "https://zeroknowledge.fm/zksummit14/?utm_source=rss&utm_campaign=x",
                   "lastmod": ""}], hub=[{"url": "https://zeroknowledge.fm/zksummit14/", "anchor": "ZK Summit",
              "via": "https://zeroknowledge.fm/blog"}])
    assert len(out) == 1 and out[0]["source"] == "sitemap"             # collapsed, baseline wins


# ── ownership guard + cross-host mirror dedup ───────────────────────────────────

@pytest.mark.parametrize("url,origin,owned", [
    ("https://gajesh.com/2024/post", "gajesh.com", True),                          # same host
    ("https://www.gajesh.com/2024/post", "gajesh.com", True),                      # www stripped
    ("https://magazine.sebastianraschka.com/p/x", "sebastianraschka.com", True),   # subdomain = owned
    ("https://theblock.co/post/1", "gajesh.com", False),                           # press ABOUT them
    ("https://henrydowling.com/x.html", "joinstash.ai", False),                    # someone else
    ("https://notgajesh.com/p", "gajesh.com", False),                              # leading-dot guard: NOT a subdomain
    ("https://evil-gajesh.com/p", "gajesh.com", False),                            # suffix ≠ subdomain
])
def test_is_owned(url, origin, owned):
    assert ld._is_owned(url, origin) is owned


def test_discover_drops_external_press_keeps_owned():
    # gajesh.com links to press ABOUT him (theblock.co) + one of his OWN posts. Auto-attribute must
    # keep only the owned post; the press is dropped, never minted as his opinion atom.
    out = _select("https://gajesh.com", baseline=[], hub=[{"url": "https://theblock.co/post/gajesh", "anchor": "The Block on Gajesh", "via": "https://gajesh.com"},
             {"url": "https://gajesh.com/2024/my-defi-post", "anchor": "My DeFi Post", "via": "https://gajesh.com"}])
    assert {e["url"] for e in out} == {"https://gajesh.com/2024/my-defi-post"}      # press dropped


def test_discover_reaches_the_authors_work_on_a_host_they_do_not_own():
    """The corpus miss this arm exists for. Measured on karpathy.ai: the host rule alone
    kept 3 of his 55 own links, because his essays are on `karpathy.github.io` and his project
    pages under `cs.stanford.edu/people/karpathy/`, and neither is a subdomain of his site.

    The press link is in the same batch on purpose — the arm must widen recall without admitting
    writing ABOUT him."""

    out = _select("https://karpathy.ai", baseline=[], hub=[{"url": "https://cs.stanford.edu/people/karpathy/advice.html", "anchor": "undergrads",
              "via": "https://karpathy.ai"},
             {"url": "https://karpathy.github.io/2019/04/25/recipe/", "anchor": "A Recipe",
              "via": "https://karpathy.ai"},
             {"url": "https://www.wired.com/2015/01/karpathy/", "anchor": "Wired article",
              "via": "https://karpathy.ai"}], author_name="Andrej Karpathy")

    assert {e["url"] for e in out} == {"https://cs.stanford.edu/people/karpathy/advice.html",
                                       "https://karpathy.github.io/2019/04/25/recipe/"}


def test_without_a_name_the_guard_is_exactly_the_host_rule():
    """`tokens` empty ⇒ the host arm alone. The origin host label still yields a token, so this
    pins the case where NEITHER input names the person and the function must not widen."""

    out = _select("https://blog.example.com", baseline=[], hub=[{"url": "https://cs.stanford.edu/people/karpathy/advice.html", "anchor": "undergrads",
              "via": "https://blog.example.com"}])

    assert out == []


def test_discover_keeps_owned_subdomain():
    # A custom subdomain of the author's site (his Substack magazine) IS owned → kept + attributed.
    out = _select("https://sebastianraschka.com", baseline=[], hub=[{"url": "https://magazine.sebastianraschka.com/p/llm-architectures",
                       "anchor": "LLM Architectures", "via": "https://sebastianraschka.com"}])
    assert [e["url"] for e in out] == ["https://magazine.sebastianraschka.com/p/llm-architectures"]
    assert out[0]["source"] == "hub"


def test_discover_collapses_cross_host_mirror():
    # Sitemap lists vitalik.ca; the homepage links the vitalik.eth.limo MIRROR of the SAME post
    # (same path, different host) → collapse onto the baseline, don't double-ingest under two who_id.
    out = _select("https://vitalik.eth.limo", baseline=[{"url": "https://vitalik.ca/general/2024/03/foo.html", "lastmod": ""}], hub=[{"url": "https://vitalik.eth.limo/general/2024/03/foo.html", "anchor": "Foo",
              "via": "https://vitalik.eth.limo"}])
    assert [e["url"] for e in out] == ["https://vitalik.ca/general/2024/03/foo.html"]   # one atom
    assert out[0]["source"] == "sitemap"


def test_hub_index_pages_are_not_candidates():
    # A homepage link back to /blog (an index page) must not become an article candidate.
    out = _select("https://site.com", baseline=[], hub=[{"url": "https://site.com/blog", "anchor": "Blog", "via": "https://site.com/"},
             {"url": "https://site.com/blog/real-post/", "anchor": "Real Post", "via": "https://site.com/"}])
    urls = {e["url"] for e in out}
    assert "https://site.com/blog" not in urls                  # the index page itself is excluded
    assert "https://site.com/blog/real-post/" in urls           # a post under it survives


def test_baseline_is_always_kept():
    # Baseline is the author's declared pages — it passes through untouched.
    out = _select("https://site.com", baseline=[{"url": "https://site.com/flat-slug", "lastmod": ""}], hub=[])
    assert [e["url"] for e in out] == ["https://site.com/flat-slug"]
    assert out[0]["source"] == "sitemap"


# ── marker-less owned links are kept (chrisbarber.co: 0 sitemap, 52 hub posts) ──────────────

def test_marker_less_owned_hub_links_are_kept():
    out = _select("https://chrisbarber.co", baseline=[], hub=[{"url": "https://chrisbarber.co/resonance", "anchor": "Resonance",
              "via": "https://chrisbarber.co/start-here"},
             {"url": "https://chrisbarber.co/agi-prep", "anchor": "AGI prep",
              "via": "https://chrisbarber.co/start-here"},
             {"url": "https://chrisbarber.co/about", "anchor": "About",
              "via": "https://chrisbarber.co/start-here"}])
    assert {e["url"] for e in out} == {"https://chrisbarber.co/resonance",
                                       "https://chrisbarber.co/agi-prep"}
    assert all(e["source"] == "hub" for e in out)


# ── extract_links / harvest anchor capture (the scraper the funnel rides on) ────

def test_extract_links_captures_anchor_and_all_domains():
    html = ('<a href="/writing/x/">Internal <b>Post</b></a>'
            '<a href="https://other.com/essay">External</a>'
            '<a href="#top">skip anchor</a><a href="mailto:x@y.com">mail</a>')
    links = web_links.extract_links(html, "https://eugeneyan.com/")
    by_url = {l["url"]: l["anchor"] for l in links}
    assert by_url["https://eugeneyan.com/writing/x/"] == "Internal Post"   # relative resolved + nested text
    assert "https://other.com/essay" in by_url                            # external kept
    assert not any(u.startswith(("#", "mailto:")) for u in by_url)        # in-page + mailto skipped


# ── depth-1 second level: _is_index_path + the crawl through the funnel ──────────

@pytest.mark.parametrize("url,is_index", [
    ("https://gajesh.com/writings", True),               # plural section word — the gajesh gap
    ("https://site.com/writing", True),                  # singular
    ("https://site.com/blog/archive", True),             # 2-seg, last is a section word
    ("https://site.com/essays/", True),                  # trailing slash tolerated
    ("https://site.com/writings.html", True),            # .html section page
    ("https://gajesh.com/writings/entropic", False),     # a real essay under the index — NOT an index
    ("https://site.com/2024/03/my-post", False),         # dated article
    ("https://site.com/some-flat-slug", False),          # marker-less slug
    ("https://site.com/", False),                        # homepage
    ("https://site.com/blog/tags/crypto/foo", False),    # too deep (>2 segments)
])
def test_is_index_path(url, is_index):
    assert ld._is_index_path(url) is is_index


def test_index_children_are_selected_like_any_hub_link():
    """gajesh.com: the essays live under /writings, reached one hop below the index. The walk
    hands them over tagged with the index; ownership still drops press, and the index page
    itself is no post."""
    out = _select("https://gajesh.com", [{"url": "https://gajesh.com/writings", "lastmod": ""}],
                  [{"url": "https://gajesh.com/writings/entropic", "anchor": "On entropy",
                    "via": "https://gajesh.com/writings"},
                   {"url": "https://forbes.com/gajesh-profile", "anchor": "Forbes",
                    "via": "https://gajesh.com/writings"}],
                  indexes=["https://gajesh.com/writings"])
    hub = [e for e in out if e["source"] == "hub"]
    assert [(e["url"], e["via"]) for e in hub] == [
        ("https://gajesh.com/writings/entropic", "https://gajesh.com/writings")]


def test_index_pages_are_bounded_and_skip_the_probed_hubs():
    """More index-shaped seeds than the budget: at most `_MAX_INDEX_PAGES`, and never a hub path
    the walk already read (/blog)."""
    words = ["writings", "thoughts", "words", "talks", "projects", "stories",
             "journal", "reading", "writes", "logs"]
    seeds = ["https://site.com/blog"] + [f"https://site.com/{w}" for w in words]
    picked = ld._pick_index_pages(seeds, "site.com", ld.hub_page_keys("https://site.com"))
    assert len(picked) == ld._MAX_INDEX_PAGES and "https://site.com/blog" not in picked

