"""The desktop-only sentence names only what the web connector cannot do, and the website says
the same. Topics and `watch` are gone (2026-12-06), and the connector's `oracle` lists the people
the user already follows, so neither belongs in it."""
from pathlib import Path

from pipeline.sharing import desktop_only

WEBSITE = Path(__file__).resolve().parents[2] / "website"


def test_the_sentence_names_only_what_the_connector_cannot_do():
    assert desktop_only.SENTENCE == (
        "Some things only work in the desktop app where Opyt is installed, not in claude.ai, "
        "ChatGPT or their phone apps: setting up Opyt, connecting X or Substack, and reading a "
        "paper's full text in the chat.")


def test_the_website_says_the_same():
    assert desktop_only.SENTENCE in (WEBSITE / "llms.txt").read_text()
    for page in ("llms.txt", "connector.html", "index.html"):
        text = (WEBSITE / page).read_text()
        for stale in ("new finds", "your topics", "from who you follow", "those you already follow",
                      "those I already follow"):
            assert stale not in text, (page, stale)
