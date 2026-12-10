"""A Substack a site of theirs lists on its writing page, though the Substack links none of their
accounts: willmanidis.com/writing lists minutes.substack.com's posts, and minutes names no X.

The parsers on trimmed live markup, the verdict rows on plain values, and `discover_profile` with
the network stubbed. No live call.
"""
from types import SimpleNamespace

import pytest
from bs4 import BeautifulSoup

from pipeline.oracles.discovery import backlink
from pipeline.oracles.discovery import probes
from pipeline.oracles.discovery import profile
from pipeline.oracles.discovery import shaping
from pipeline.oracles.discovery import site_sample
from pipeline.oracles.discovery.backlink import Facts
from pipeline.oracles.discovery.verdict import Candidate, judge, same_person

HOME = """<a href="/">Will Manidis</a> <a href="/writing">Writing</a> <a href="/archive">Archive</a>
<a href="http://www.linkedin.com/in/willmanidis">in</a> <a href="https://www.science.io/">ScienceIO</a>"""
WRITING = """<a href="/our-intelligence-troubles">Our Intelligence Troubles</a>
<a href="https://minutes.substack.com/p/against-taste">Against Taste</a>
<a href="https://minutes.substack.com/p/tool-shaped-objects">Tool Shaped Objects</a>
<a href="https://open.substack.com/pub/minutes/p/craft-is-the-antidote-to-slop?r=d9y63">Craft</a>
<a href="https://www.piratewires.com/p/executive-physicals">Executive Physicals</a>
<a href="https://astralcodexten.substack.com/p/one-cited-post">a post he cites</a>"""


def test_a_home_page_names_its_writing_pages():
    soup = BeautifulSoup(HOME + '<a href="https://other.example/blog">x</a> <a href="/blog/">Blog</a>',
                         "html.parser")
    assert backlink.writing_pages(soup, "https://willmanidis.com") == [
        "https://willmanidis.com/writing", "https://willmanidis.com/blog/"]


def test_a_writing_page_lists_the_substacks_it_links_two_posts_of():
    """Three of minutes' posts (one by share link) are a list; one Astral Codex Ten post is a
    citation."""
    assert backlink.listed_publications([("https://willmanidis.com/writing", WRITING)]) == (
        "https://minutes.substack.com",)


def test_a_substacks_owner_is_read_from_its_profile():
    f = backlink.facts_from_substack_profile("minutes.substack.com",
                                             {"name": "Will Manidis", "userLinks": []})
    assert f.owner == "Will Manidis" and f.links_to == frozenset()


@pytest.mark.parametrize("owner,name,same", [
    ("Will Manidis", "Will Manidis", True),
    ("Lihong", "Lihong | Freeport", True),
    ("James Gill", "jamesgill", True),
    ("Zvi Mowshowitz", "Rob Wiblin", False),
    ("80,000 Hours", "Rob Wiblin", False),
    ("", "Will Manidis", False),
])
def test_the_owner_is_the_oracle(owner, name, same):
    assert same_person(owner, name) is same


MINUTES = Candidate("minutes.substack.com", "https://minutes.substack.com",
                    via="willmanidis.com", listed=True)
IDS = frozenset({"x.com/willmanidis", "willmanidis.com"})


def _one(c, f, name="Will Manidis"):
    (v,) = judge([c], {c.key: f}, oracle_ids=IDS, known=frozenset({"x.com/willmanidis"}), name=name)
    return v


def test_a_listed_substack_their_namesake_owns_is_sure():
    v = _one(MINUTES, Facts(MINUTES.key, True, frozenset(), None, True, owner="Will Manidis"))
    assert v.verdict == "sure" and v.source_type == "substack"
    assert v.reasons == ("listed on willmanidis.com",)


def test_a_listed_substack_someone_else_owns_drops():
    """80000hours.org's podcast pages list Zvi Mowshowitz's posts."""
    c = Candidate("thezvi.substack.com", "https://thezvi.substack.com", via="80000hours.org", listed=True)
    assert _one(c, Facts(c.key, True, frozenset(), None, True, owner="Zvi Mowshowitz"),
                name="Rob Wiblin").verdict == "drop"


def test_their_site_leads_discovery_to_their_substack(monkeypatch):
    """Their X bio declares willmanidis.com; its /writing lists minutes; minutes is read and its
    owner is them."""
    monkeypatch.setattr(probes, "probe_twitter_bio", lambda u: (
        {"display_name": "Will Manidis", "bio": "", "website": "https://willmanidis.com"},
        [shaping.DiscoveredSource("blog", "https://willmanidis.com")]))
    reads = []

    def get(url, **kw):
        reads.append(url)
        page = {"https://willmanidis.com": HOME, "https://willmanidis.com/writing": WRITING}.get(url)
        if page is not None:
            return SimpleNamespace(status_code=200, url=url, text=page)
        if url == "https://minutes.substack.com/api/v1/publication/users/ranked?public=true":
            return SimpleNamespace(status_code=200, url=url, json=lambda: [{"handle": "minutes"}])
        if url == "https://substack.com/api/v1/user/minutes/public_profile":
            return SimpleNamespace(status_code=200, url=url, json=lambda: {"name": "Will Manidis"})
        return SimpleNamespace(status_code=404, url=url, text="")
    monkeypatch.setattr(backlink.requests, "get", get)
    monkeypatch.setattr(profile.site_sample, "read", lambda url: site_sample.Sample(2, False))

    verdicts = {v["key"]: v for v in profile.discover_profile("WillManidis")["verdicts"]}
    assert verdicts["minutes.substack.com"]["verdict"] == "sure"
    assert verdicts["minutes.substack.com"]["reasons"] == ("listed on willmanidis.com",)
    assert verdicts["willmanidis.com"]["verdict"] == "also"     # a link list and photos: a project
    assert "https://willmanidis.com/archive" not in reads      # only writing pages are read


def test_a_page_substack_serves_lists_nothing():
    """centuryofbio.com is a Substack on its own domain: its pages link its own posts."""
    page = '<script src="https://substackcdn.com/x.js"></script>' + WRITING
    assert backlink.substack_posts(page, "https://centuryofbio.com/p/a") == {}
    assert backlink.substack_posts(WRITING, "https://willmanidis.com/writing")[
        "https://minutes.substack.com"] == ["against-taste", "craft-is-the-antidote-to-slop", "tool-shaped-objects"]


def test_a_custom_domain_substack_is_listed_by_its_post_addresses():
    """neweconomies.com links its Substack as www.neweconomies.co/p/…; its own /p/ pages are its own."""
    page = ('<a href="https://www.neweconomies.co/p/mediatitans">a</a>'
            '<a href="https://www.neweconomies.co/p/ycstartups2025">b</a>'
            '<a href="https://neweconomies.com/p/about">c</a><a href="https://neweconomies.com/p/team">d</a>')
    assert backlink.listed_publications([("https://neweconomies.com", page)]) == ("https://www.neweconomies.co",)


def test_a_site_mirroring_itself_to_a_substack_lists_nothing():
    """freeportmarkets.com's logbook pages each link the same post on freeportlogbook.substack.com."""
    posts = {"https://freeportlogbook.substack.com": ["fixed-income", "hedging-errors", "index-investing"]}
    own = ["https://freeportmarkets.com/logbook/fixed-income.html",
           "https://freeportmarkets.com/logbook/hedging-errors.html"]
    assert backlink.listed(posts, own) == ()
    assert backlink.listed(posts, own[:1]) == ("https://freeportlogbook.substack.com",)


def test_a_substack_a_sites_sampled_pages_list_is_a_candidate(monkeypatch):
    """willmanidis.com's sampled pages list minutes; its sample adds it to what the site lists."""
    sample = site_sample.Sample(2, False, posts={"https://minutes.substack.com": ["a", "b"]},
                                urls=["https://willmanidis.com/one"])
    monkeypatch.setattr(profile.site_sample, "read", lambda url: sample)
    site = Candidate("willmanidis.com", "https://willmanidis.com", declared="in their X bio")
    f = profile.sample_site(site, Facts("willmanidis.com", True), IDS, "Will Manidis")
    assert f.writes is False and profile._one_hop([site], {site.key: f}, IDS) == [MINUTES]


def test_a_home_page_that_links_its_substacks_posts_lists_it():
    """neweconomies.com's home links four posts of www.neweconomies.co; no writing page needed."""
    home = "".join(f'<a href="https://www.neweconomies.co/p/{s}">x</a>' for s in ("mediatitans", "ycstartups2025"))
    f = backlink.facts_from_html("neweconomies.com", home, "https://neweconomies.com/")
    assert f.writing == () and backlink.listed_on(f) == ("https://www.neweconomies.co",)
