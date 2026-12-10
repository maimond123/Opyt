"""
pipeline/look/source_search.py — the `Adapter` contract: what `look` needs from a source it
searches.

One job per adapter: take a name plus "everything since T", return candidates. No judgement,
storage or dedup; `lanes` and `look` own those.
The transport is platforms'; an adapter maps what it returns to `Candidate`s. `adapters` builds
the registry.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from pipeline.look.candidates import Candidate


class Adapter(Protocol):
    """A search adapter: a name plus "everything since T" → `Candidate`s.

    What every adapter must have is `slug` and `search`. `lanes` also reads three optional
    declarations, each with the default it applies when an adapter leaves one out:

      `min_interval_s`     the courtesy gap between two requests to the source (0: no pacing);
      `max_window_days`    how far back the source can usefully be asked at all, whatever window
                           the caller wants (0: any window — see `lanes.window_days`);
      `available()`        whether the host is worth asking now (True);
      `refusal()`          while not available, the `Refused` its breaker opened on (None);
      `unavailable_says`,  the words, and the user's step, for being unavailable with no
      `unavailable_step`   refusal ("it failed several times in a row"; no step).

    """
    slug: str

    def search(self, query: str, *, since: datetime | None, limit: int, now: datetime,
               context: tuple[str, ...] | list[str] = ()) -> list[Candidate]:
        """Search a lower-bound window, with `now` as its current time. `context` is the
        name's context words (`look`'s `context`): words that narrow a name on a source that
        searches loose text. Only X reads them; every other source takes and ignores
        them."""
        ...


def available(adapter) -> bool:
    """Whether a source is worth asking right now: its `available()`, read fail-open, and True for
    an adapter that declares none. `lanes` asks it before each source's lane."""
    probe = getattr(adapter, "available", None)
    try:
        return True if probe is None else bool(probe())
    except Exception:
        return True


def standing_refusal(adapter):
    """The refusal a source that is not available keeps, read fail-open like `available`: None
    for an adapter that declares no `refusal()`, or whose read fails."""
    probe = getattr(adapter, "refusal", None)
    try:
        return None if probe is None else probe()
    except Exception:
        return None
