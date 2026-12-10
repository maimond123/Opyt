"""Whether a website of the Oracle's holds their writing (pipeline/oracles/discovery/writing.py),
and the sample discovery reads for it (pipeline/oracles/discovery/site_sample.py).

The cases are measured ones: the product, listing and company sites discovery let in, and the
writing sites the first rules wrongly dropped (2026-11-16 plan). The labeled-site regression is
`test_writing_labeled_sites.py`. No live call.
"""
from __future__ import annotations

import pytest

from pipeline import robots
from pipeline.oracles.discovery import site_sample, writing
from pipeline.platforms.web import discover

SITE = dict(listed=200, name="Dana Writer", feed=False, typed=False, scoped=False, links_back=False)


def page(url="https://dana.example/p", prose=400, date="", bylines=(), product=False,
         organization=False, sells=False):
    return {"url": url, "prose": prose, "date": date, "bylines": list(bylines), "product": product,
            "organization": organization, "sells": sells}


def pages(n, start=0, **kw):
    return [page(url=f"https://dana.example/p{start + i}", **kw) for i in range(n)]


def dated(n, **kw):
    return [page(url=f"https://dana.example/p{i}", date=f"2025-01-{i + 1:02d}", **kw) for i in range(n)]


def decide(site_pages, template=0.0, url="https://notes.example", **site):
    return writing.decide(url, {"template": template, "pages": site_pages}, **{**SITE, **site})


@pytest.mark.parametrize("case,verdict,reason", [
    ("feed and prose", decide(pages(20), feed=True), "a feed and prose"),
    ("dated prose, no feed", decide(dated(20)), "prose published over time"),
    # familyhomefinder.com: 13 of 18 dated pages stamped on one day.
    ("one day's stamp", decide([page(url=f"https://h.example/{i}", date="2026-04-30") for i in range(20)]),
     "mostly prose"),
    ("undated, mostly prose", decide(pages(16) + pages(4, start=16, prose=0)), "mostly prose"),
    ("undated, half prose, theirs", decide(pages(11) + pages(9, start=11, prose=0), url="https://danawriter.com"),
     "their own site, mostly prose"),
])
def test_writing_is_kept(case, verdict, reason):
    assert verdict.keep and verdict.reason == reason


@pytest.mark.parametrize("case,verdict,reason", [
    ("templated catalog", decide(pages(20), template=0.12, feed=True), "generated pages"),
    ("a store", decide(pages(20, product=True)), "a store"),
    ("a company's site", decide(dated(20, organization=True)), "a company's site"),
    ("staff writers", decide([page(url=f"https://l.example/{i}", date=f"2025-02-{i + 1:02d}",
                                   bylines=[f"Staff {i % 3}"]) for i in range(20)], feed=True),
     "written by other people"),
    ("half prose, not theirs", decide(pages(11) + pages(9, start=11, prose=0)), "no sign of writing"),
    ("half prose, selling", decide(pages(11, sells=True) + pages(9, start=11, prose=0, sells=True),
                                    url="https://danawriter.com"), "no sign of writing"),
    ("someone else's article", decide(dated(7), scoped=True, listed=8,
                                      url="https://slatestarcodex.com/2018/09/12/in-the-balance"),
     "a path on someone else's site that does not link back"),
    ("nothing readable", decide([]), "no readable pages"),
    # armincat.com's five essays: under SMALL listed pages, too little to judge (2026-12-05).
    ("a small site", decide(dated(5), listed=5, feed=True), "too small to judge"),
])
def test_everything_else_is_dropped(case, verdict, reason):
    assert not verdict.keep and verdict.reason == reason


def test_a_site_named_after_the_oracle_is_theirs_whoever_signs():
    """a16zcrypto.com for a16z crypto: partners sign every post."""
    staff = [page(url=f"https://a16zcrypto.com/{i}", date=f"2025-03-{i + 1:02d}",
                  bylines=[f"Partner {i % 4}"], organization=True) for i in range(20)]
    assert decide(staff, url="https://a16zcrypto.com", name="a16z crypto", feed=True).keep


def test_a_site_they_sign_is_theirs_whatever_it_declares():
    """mdm.co: every page carries WordPress's publisher Organization; every post is signed Eric
    Benjamin Seufert."""
    posts = dated(20, bylines=["Eric Benjamin Seufert"], organization=True)
    assert decide(posts, url="https://mdm.co", name="Eric Seufert", feed=True).keep
    assert not decide(dated(20, organization=True), url="https://mdm.co", name="Eric Seufert").keep


def test_one_consistent_author_is_the_oracle_under_another_name():
    """stephango.com for the X account "kepano": every post is signed Steph Ango."""
    posts = dated(20, bylines=["Steph Ango"])
    assert decide(posts, url="https://stephango.com", name="kepano", feed=True).keep


ARTICLE = ("<html><head>{head}</head><body><article><p>{body}</p></article></body></html>")
PROSE = " ".join(["The argument here is that writing is published over time by its author."] * 10)
_VOCAB = ("markets models labor capital cities rivers engines habits courts essays maps farms "
          "prices schools ships forests ledgers songs bridges clocks").split()


def essay(n: int) -> str:
    """A distinct essay per n: real posts share no sentence skeletons, generated pages do."""
    words = _VOCAB[n % len(_VOCAB):] + _VOCAB[:n % len(_VOCAB)]
    return " ".join(f"{a} shape {b} more than {c} admit, and {d} follow." for a, b, c, d in
                    zip(words, words[1:], words[2:], words[3:]))


def test_a_nested_offer_is_not_a_product_page():
    """multicoin.capital's FinancialService carries an Offer; its pages are essays."""
    nested = ('<script type="application/ld+json">{"@type":"FinancialService",'
              '"hasOfferCatalog":{"@type":"OfferCatalog","itemListElement":[{"@type":"Offer"}]}}</script>')
    product = '<script type="application/ld+json">{"@type":"Product","name":"Pouch"}</script>'
    assert not writing.page_signals("https://m.example/a", ARTICLE.format(head=nested, body=PROSE))["product"]
    assert writing.page_signals("https://s.example/p", ARTICLE.format(head=product, body=PROSE))["product"]


def test_cjk_prose_is_counted():
    """zenn.dev and b1tg.github.io read as empty when words meant spaces."""
    ja = "Denoのフロントエンド開発の動向について、ここ半年程でまた大きな動きがありましたので、改めてまとめます。" * 6
    signals = writing.page_signals("https://zenn.dev/u/articles/a", ARTICLE.format(head="", body=ja))
    assert writing.measure([signals])["pages"][0]["prose"] >= writing.PROSE_WORDS


def test_repeated_text_earns_credit_once():
    """hotelist.com: 19 hotel pages share one generated description."""
    html = ARTICLE.format(head="", body=PROSE)
    signals = [writing.page_signals(f"https://h.example/{i}", html) for i in range(3)]
    assert [p["prose"] > 0 for p in writing.measure(signals)["pages"]] == [True, False, False]


def test_the_cms_posts_children_are_the_only_ones_read():
    children = ["https://mdm.co/post-sitemap.xml", "https://mdm.co/post-sitemap2.xml",
                "https://mdm.co/page-sitemap.xml", "https://mdm.co/darkpoolapps-sitemap.xml"]
    assert discover.children_to_read(children) == (children[:2], True)
    plain = ["https://x.example/sitemap-1.xml", "https://x.example/page-sitemap.xml"]
    assert discover.children_to_read(plain) == (["https://x.example/sitemap-1.xml"], False)


class Response:
    headers = {}

    def __init__(self, text, status=200, url=""):
        self.text, self.status_code, self.url = text, status, url


def _site(monkeypatch, urls, answer, typed=False):
    monkeypatch.setattr(site_sample.discover, "fetch_sitemap_urls",
                        lambda base: [{"url": u, "lastmod": "", **({"typed": True} if typed else {})}
                                      for u in urls])
    monkeypatch.setattr(site_sample, "request", lambda get, url, **kw: answer(url))


def test_a_sample_reads_at_most_twenty_listed_pages(monkeypatch):
    urls = [f"https://writer.example/posts/{i}" for i in range(30)]
    _site(monkeypatch, urls, lambda url: Response(ARTICLE.format(head="", body=essay(1)), url=url), typed=True)
    s = site_sample.read("https://writer.example")
    assert s.listed == 30 and s.typed and len(s.pages) == writing.SAMPLE == len(set(s.urls))
    assert s.urls == site_sample.read("https://writer.example").urls       # the same pages each time


def test_a_declared_path_is_sampled_under_that_path(monkeypatch):
    urls = ["https://a16z.com/disclosures/1", "https://a16z.com/portfolio/2", "https://a16z.com/disclosures"]
    _site(monkeypatch, urls, lambda url: Response(ARTICLE.format(head="", body=PROSE), url=url))
    s = site_sample.read("https://a16z.com/disclosures")
    assert s.listed == 2 and sorted(s.urls) == ["https://a16z.com/disclosures", "https://a16z.com/disclosures/1"]


def test_a_page_that_refuses_or_robots_closes_is_left_out(monkeypatch):
    """willmanidis.com has a password page, and its listing carries x.com posts robots.txt closes."""
    def answer(url):
        if url.endswith("/0"):
            raise robots.Disallowed(f"robots.txt disallows {url}")
        if url.endswith("/1"):
            return Response("", status=401, url=url)
        return Response(ARTICLE.format(head="", body=PROSE), url=url)
    _site(monkeypatch, [f"https://w.example/p/{i}" for i in range(3)], answer)
    assert site_sample.read("https://w.example").urls == ["https://w.example/p/2"]


def test_a_sample_every_read_of_which_failed_is_no_sample(monkeypatch):
    """An outage is not a site with nothing on it: discovery judges it on a later pass."""
    def answer(url):
        raise ConnectionError("down")
    _site(monkeypatch, [f"https://w.example/p/{i}" for i in range(3)], answer)
    assert site_sample.read("https://w.example") is None
    _site(monkeypatch, [], answer)
    assert site_sample.read("https://w.example").listed == 0        # lists nothing: a fact, judged


def test_the_sample_gathers_the_substacks_its_pages_link(monkeypatch):
    listing = "".join(f'<a href="https://minutes.substack.com/p/post-{i}">p</a>' for i in range(3))
    _site(monkeypatch, ["https://willmanidis.com/writing"],
          lambda url: Response(ARTICLE.format(head="", body=PROSE) + listing, url=url))
    s = site_sample.read("https://willmanidis.com")
    assert s.posts == {"https://minutes.substack.com": ["post-0", "post-1", "post-2"]}
