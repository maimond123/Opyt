"""
service/pages/store.py — the box's own part of pages of sources, beside the shipped code that
draws and keeps them (`pages/`): whether its disk can spare a new page's PDFs, and the nightly
sweep of folders no page names (`service/DEPLOY.md`, "Nightly", calls `purge`).
"""
from __future__ import annotations

import shutil

from opyt_core.paths import opyt_path
from pages import store
from service import db, uploads


def has_room() -> bool:
    """Whether the disk can spare a page's PDFs: the free space uploads keep in reserve."""
    return shutil.disk_usage(opyt_path()).free >= uploads.FREE_BYTES_FLOOR


def purge(now: float) -> int:
    """Sweep `service.db`'s page folders that no page names (`pages.store.purge`)."""
    with db.opened() as conn:
        return store.purge(conn, now)
