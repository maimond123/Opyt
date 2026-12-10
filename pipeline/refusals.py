"""
pipeline/refusals.py — what a source's refusal means to the user: the words, the one thing they
can do about it, when it clears, and whether it refuses the whole source rather than one item.

Transports recognise their own refusals and raise `platforms.errors.Refused` (or, for X, the
older `XRateLimited` and `SyncAuthError`); this module decides what each one says, once, for
every place a failure reaches the user: `look`'s per-source status, the scrapers' pause, and
`progress` with its rider. Only refusals seen in a real answer, or already handled, get words:

  | refusal                          | says                               | step               | clears          |
  |----------------------------------|------------------------------------|--------------------|-----------------|
  | X `locked` (code 326)            | the account is locked              | unlock at x.com    | never by itself |
  | OpenAlex `daily_limit` (no key)  | the free daily allowance is spent  | add a free key     | its `until`     |
  | OpenAlex `key_daily_limit`       | this key's daily allowance is spent| none               | its `until`     |
  | X session dead (`SyncAuthError`) | X needs reconnecting               | onboard(source=x)  | never by itself |
  | X window spent (`XRateLimited`)  | X's 15-minute window is spent      | none               | `reset_at`      |
  | GitHub `rate_limit` (no token)   | the search limit is spent          | connect GitHub     | its `until`     |
  | GitHub `key_rate_limit`          | the sign-in's search limit is spent| none               | its `until`     |

Anything else is no refusal here (None), and keeps its own words as a plain failure.
"""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.ingestion.utils import SyncAuthError
from pipeline.platforms.errors import Refused
from pipeline.platforms.x.rate import XRateLimited

# The `cause` a scraper's pause carries for a refusal: `refused:<source>:<reason>`.
CAUSE_PREFIX = "refused:"


@dataclass(frozen=True)
class Meaning:
    source: str
    reason: str
    says: str
    step: str | None
    until: float | None      # unix seconds it clears; None when time will not clear it
    whole_source: bool       # every request to the source fails alike, not just this item's

    @property
    def cause(self) -> str:
        """The scrapers' pause cause for this refusal."""
        return f"{CAUSE_PREFIX}{self.source}:{self.reason}"


# The key a dead X session (`SyncAuthError`) speaks under: its pause cause, as in `STUCK_WORDS`.
SESSION = "x_session"

# source:reason → (says, step). The step is what the user can do; None when nothing they do helps.
WORDS = {
    SESSION: ("X needs reconnecting: the session on this install was rejected.",
              "onboard(source='x')"),
    "x:locked": ("The user's X account is locked: X refuses every request until it is unlocked.",
                 "unlock the account at x.com"),
    "openalex:daily_limit": ("OpenAlex's free daily allowance for this network is used up; it "
                             "resets at midnight UTC.",
                             "add a free OpenAlex key: onboard(start='openalex')"),
    "openalex:key_daily_limit": ("This OpenAlex key's daily allowance is used up; it resets at "
                                 "midnight UTC.", None),
    "github:rate_limit": ("GitHub's search limit for this network without a GitHub sign-in is "
                          "used up; it resets within a minute.",
                          "connect GitHub for three times the limit: onboard(start='github')"),
    "github:key_rate_limit": ("GitHub's search limit for this GitHub sign-in is used up; it "
                              "resets within a minute.", None),
}

# The sentence a pick's `stuck` cause becomes in the rider (`told`), with `{who}`.
STUCK_WORDS = {
    "x_session": "X needs reconnecting before more of {who}'s posts can come in.",
    "x:locked": "{who}'s posts can't come in: the user's X account is locked. Unlock it at x.com, "
              "then ask again.",
    "openalex:daily_limit": "{who}'s papers wait for OpenAlex's free daily allowance, which "
                            "resets at midnight UTC; a free OpenAlex key "
                            "(onboard(start='openalex')) raises it.",
    "openalex:key_daily_limit": "{who}'s papers wait for this OpenAlex key's daily allowance, "
                                "which resets at midnight UTC.",
}


def meaning(exc: BaseException) -> Meaning | None:
    """What this failure means to the user, or None when it is not a refusal this module names."""
    if isinstance(exc, Refused):
        words = WORDS.get(f"{exc.source}:{exc.reason}")
        if words is None:
            return None
        return Meaning(exc.source, exc.reason, words[0], words[1], exc.until, whole_source=True)
    if isinstance(exc, SyncAuthError):
        says, step = WORDS[SESSION]
        return Meaning("x", "signed_out", says, step, None, whole_source=True)
    if isinstance(exc, XRateLimited):
        return Meaning("x", "rate_window", "X's 15-minute request window is spent.", None,
                       exc.reset_at, whole_source=True)
    return None


def from_cause(cause: str | None) -> str | None:
    """The `source:reason` a scraper's pause cause names, or None when it is not a refusal's."""
    if cause and cause.startswith(CAUSE_PREFIX):
        return cause[len(CAUSE_PREFIX):]
    return None
