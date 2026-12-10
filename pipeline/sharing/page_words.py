"""
pipeline/sharing/page_words.py — what a reader view tells the host, worded once for the Mac's
`reader_view` and the connector's: how to make something readable of an answer, and what to do
with a page just made (`made_message`), and how to answer from the list of them
(`listed_message`).
"""
from __future__ import annotations

# Rides every search and open answer on the user's own library, on both servers: the host decides
# how to make something readable when the user asks, which can be long after any offer, and a
# tool's description may not be in its context then (clients that load tools on demand).
READABLE = (
    "When the user wants any of this as something to read, keep or send, or written up (a page, "
    "a doc, a report, a summary), make it with `reader_view`: the atom_id of each item you cite, "
    "and your write-up as `answer`. It shows the answer and every source whole on one page, so "
    "do not make an artifact or a document of it with your own tools unless the user names one.")


_NOT_ALSO = ("The page is what they asked for: do not also make an artifact, document or page "
             "of the same answer with your own tools.")


def _left_out(missing: list[str]) -> str:
    return (f" {len(missing)} of the ids are not in the user's library and are not on it."
            if missing else "")


def made_message(missing: list[str]) -> str:
    """What the host does with a page just made on the box, from the Mac or the connector."""
    return ("Give the user the link as a markdown link whose text is the page's title, and say in "
            "the same line that anyone with the link can read it and comment on it, and that it "
            "is kept until they take it down. " + _NOT_ALSO + _left_out(missing))


def listed_message(count: int) -> str:
    """What the host does with the list of the library's reader views."""
    if not count:
        return ("This library has made no reader views yet. Offer to make one with `reader_view` "
                "from what the user is reading or asking about.")
    return ("Answer from these pages: each is a reader view the user made, from any device, "
            "with its sources and how many comments it has. Name each page you mention as a "
            "markdown link to its `url`. To make a new one, use `reader_view`.")
