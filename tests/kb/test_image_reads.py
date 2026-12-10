"""The chart reads stored before Opyt stopped reading images, replayed onto renders
(`pipeline/kb/image_reads.py`): a stored read renders as it did, anything else renders bare, and
nothing is read or written."""
from __future__ import annotations

import pytest

from pipeline.kb import image_reads

URL = "https://pbs.twimg.com/media/a.jpg"


def _tweet(url=URL, quoted=None):
    t = {"id": "1", "extendedEntities": {"media": [{"type": "photo", "media_url_https": url}]}}
    if quoted:
        t["quoted_tweet"] = quoted
    return t


def test_a_stored_chart_read_is_attached_with_its_lead_in_stripped():
    t = _tweet()
    image_reads.attach_cached(t, {URL: {"text": "Here's a detailed extraction of the chart:\n"
                                                "**Title:** CPI", "kind": "chart"}})
    photo = t["extendedEntities"]["media"][0]
    assert photo["description"] == "**Title:** CPI"
    assert photo["media_read"] == {"kind": "chart", "substance": True}


def test_a_quoted_posts_photo_gets_its_read_too():
    quoted = _tweet("https://pbs.twimg.com/media/q.jpg")
    t = {"id": "2", "quoted_tweet": quoted}
    image_reads.attach_cached(t, {"https://pbs.twimg.com/media/q.jpg":
                                  {"text": "a chart", "kind": "chart"}})
    assert quoted["extendedEntities"]["media"][0]["description"] == "a chart"


@pytest.mark.parametrize("entry, attached", [
    ({"text": "", "kind": "not_chart"}, {"kind": "not_chart", "substance": False}),
    ({"text": "", "kind": "photo"}, {"kind": "not_chart", "substance": False}),   # legacy
    ({"text": "an OCR transcription", "kind": "document"}, None),                 # never replayed
    ("a bare legacy string", None),
    (None, None),                                                                  # never read
])
def test_what_each_stored_entry_attaches(entry, attached):
    t = _tweet()
    image_reads.attach_cached(t, {URL: entry} if entry is not None else {})
    photo = t["extendedEntities"]["media"][0]
    assert photo.get("media_read") == attached and "description" not in photo


def test_a_page_someone_chose_splices_its_stored_reads_beside_each_image():
    md = "intro\n![fig](/img/a.png)\n![other](https://cdn.example.com/b.png)\nend"
    cache = {"https://blog.example.com/img/a.png": {"text": "line one\n\nline two",
                                                    "kind": "chart"}}
    out = image_reads.splice_markdown_images(md, cache, entry_mode="oracle-footprint",
                                             base_url="https://blog.example.com/post")
    assert out == ("intro\n![fig](/img/a.png)\n*Image:* line one line two\n"
                   "![other](https://cdn.example.com/b.png)\nend")


def test_a_linked_page_renders_its_images_bare():
    md = "![fig](https://cdn.example.com/a.png)"
    cache = {"https://cdn.example.com/a.png": {"text": "a chart", "kind": "chart"}}
    assert image_reads.splice_markdown_images(md, cache, entry_mode="author_referenced") == md


@pytest.mark.parametrize("entry_mode", ["user-saved", "author_referenced"])
def test_a_base64_image_is_replaced_by_its_alt_text_on_every_page(entry_mode):
    md = "before ![a diagram](data:image/png;base64,AAAA) after"
    assert image_reads.splice_markdown_images(md, {}, entry_mode=entry_mode) == \
        "before a diagram after"


def test_a_missing_cache_file_is_an_empty_cache(tmp_path):
    assert image_reads.load_image_cache(tmp_path) == {}
