"""The run every saved-post source shares: the units it owes and when it is next due, the stored
image reads it renders with, and the lease check before its write.

Each source keeps only what differs: X's version check and conversation mark
(`bookmarks.SavedXPosts`), Substack's body fetch, publication host and outage
(`substack_saved.SavedSubstackPosts`).
"""

from datetime import datetime
from typing import Callable

from opyt_core.paths import opyt_home
from pipeline.curation import saved_items
from pipeline.kb.image_reads import load_image_cache
from pipeline.worker.quota_loop import retries
from pipeline.worker.quota_loop.source import Changed, Item, Unit


def owed_units(conn, platform: str, prefix: str, now: datetime,
               host: Callable[[saved_items.Saved], str | None] = lambda saved: None) -> list[Unit]:
    """One unit per owed saved post that may run now, charged to its saved-item row."""
    return [Unit(f"{prefix}:{s.item}", s,
                 item=Item(saved_items.ROWS, (s.platform, s.item, s.revision), s.retry,
                           platform=platform),
                 host=host(s))
            for s in saved_items.owed(conn, platform)
            if retries.may_run(s.retry.retry_at, s.retry.failures, now)]


def next_due(conn, platform: str) -> datetime | None:
    """The earliest retry among the owed saved posts; None when none waits."""
    return retries.earliest_retry(s.retry for s in saved_items.owed(conn, platform))


def image_cache() -> dict:
    """The stored image reads (`kb/image_reads.py`) one unit renders with."""
    return load_image_cache(opyt_home())


def require_lease(lease_lost: Callable[[], bool]) -> None:
    """The first refusal before a saved post's write, inside its transaction."""
    if lease_lost():
        raise Changed("saved-posts lease lost")
