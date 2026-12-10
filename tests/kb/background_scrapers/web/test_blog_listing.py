"""The blog walk's listing rules, which apply to every website it walks (an Oracle's root or one
the user added; a website discovery finds is never walked, 2026-12-05). No live call."""
from __future__ import annotations

from pipeline.oracles.sources.archive.blog import Blog
from pipeline.worker.quota_loop.source import Context


class Response:
    headers = {}

    def __init__(self, text, status=200, url=""):
        self.text, self.status_code, self.url = text, status, url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


SPEC = {"url": "https://writer.example", "type": "blog", "since": None, "author": "Writer"}


def _select_cursor(spec, urls):
    return {**Blog().initial(spec), "phase": "select", "urls": [],
            "baseline": [{"url": u, "lastmod": ""} for u in urls], "links": []}


def test_every_listed_page_is_handed_over():
    urls = [f"https://writer.example/posts/{i}" for i in range(3)]
    page = Blog().page(SPEC, _select_cursor(SPEC, urls), Context("web"))
    assert [d["url"] for _k, d in page.documents] == urls


def test_a_declared_path_is_walked_under_that_path():
    """a16z.com/disclosures became a walk of all of a16z.com."""
    spec = {**SPEC, "url": "https://a16z.com/disclosures"}
    urls = ["https://a16z.com/disclosures/terms", "https://a16z.com/portfolio/x"]
    page = Blog().page(spec, _select_cursor(spec, urls), Context("web"))
    assert [d["url"] for _k, d in page.documents] == ["https://a16z.com/disclosures/terms"]


def test_a_guessed_path_that_refuses_is_not_there(monkeypatch):
    """gavin-baker.medium.com answers 403 to /wp-sitemap.xml; the walk goes on to its feed."""
    monkeypatch.setattr("pipeline.oracles.sources.archive.blog.request",
                        lambda get, url, **kw: Response("", status=403, url=url))
    cursor = Blog().initial(SPEC)
    assert cursor["phase"] == "sitemap"
    page = Blog().page(SPEC, cursor, Context("web"))
    assert page.cursors and page.cursors[0]["visited"]
