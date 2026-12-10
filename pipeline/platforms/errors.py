"""The neutral failures a platform read raises when it cannot complete, shared by every client
that searches an outside source (the paper registries, GitHub and X).

`Refused` is the contract between a source's transport and everything that reports a failure: a
transport that recognises a refusal raises it with the reason, and `pipeline/refusals.py` decides
what that reason means to the user. It is a `SourceError`, so every caller that catches those
keeps working unchanged. A breaker keeps the refusal it last recorded (`note`); `held`,
`standing` and `forget` read it back, for every source whose transport runs behind one.
"""

from __future__ import annotations

import json
import time


class SourceError(RuntimeError):
    """A source client could not complete its request."""


class Refused(SourceError):
    """The source answered, and refused: `reason` names why (`locked`, `daily_limit`, ...),
    `until` is the unix instant it clears (None when time will not clear it), and `detail` is the
    source's own words."""

    def __init__(self, source: str, reason: str, until: float | None = None, detail: str = ""):
        self.source = source
        self.reason = reason
        self.until = until
        self.detail = (detail or "")[:300]
        super().__init__(f"{source} refused ({reason}): {self.detail}")

    def note(self) -> str:
        """The refusal as one line of text, for a store that keeps only text (the breaker's
        `last_failure`); `from_note` reads it back."""
        return json.dumps({"refused": self.source, "reason": self.reason, "until": self.until,
                           "detail": self.detail})

    @classmethod
    def from_note(cls, text: str | None) -> Refused | None:
        """The refusal a `note` wrote, or None for any other text (a stored failure that was not
        a refusal, or one written before refusals were kept)."""
        try:
            data = json.loads(text or "")
            return cls(data["refused"], data["reason"], data["until"], data["detail"])
        except (ValueError, TypeError, KeyError):
            return None


def held(breaker) -> Refused | None:
    """The refusal `breaker` last recorded, while its `until` is still ahead; None when the last
    failure was not a refusal or the refusal has cleared."""
    refusal = Refused.from_note(breaker.last_failure())
    if refusal is None or (refusal.until is not None and refusal.until <= time.time()):
        return None
    return refusal


def standing(breaker) -> Refused | None:
    """The refusal an open breaker opened on, while it still holds: None when the breaker would
    let a call through, or when it is open on something else. Read-only (`peek`), so it never
    claims the half-open trial."""
    return None if breaker.peek() else held(breaker)


def forget(breaker) -> bool:
    """Forget the refusal `breaker` keeps, because it no longer applies: a key or sign-in was
    just stored, so the limit it spoke of is not the one requests spend now. The breaker closes,
    so the next request goes out instead of answering from the old refusal. True when one stood;
    a breaker open on anything else is left as it is."""
    if held(breaker) is None:
        return False
    breaker.record_success()               # closed, with its failures and the refusal cleared
    return True
