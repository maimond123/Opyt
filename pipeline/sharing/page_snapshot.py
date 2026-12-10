"""
pipeline/sharing/page_snapshot.py — the `pages` job: keep a copy on this Mac of every reader view
this library made, with every comment on it, so losing the box loses none of them.

Every page lives on the box (`page.py`), made from this Mac or from the user's phone. This job asks
the box for all of them, whole (`client.export_pages`), and writes them to `pages-backup.json` in
the Opyt home, replacing the last copy in one rename. A failed call writes nothing, so the last
good copy stays. A paper's PDF is not copied: the page fetches it again from where it came from.

An install that has made no page holds no token and asks nothing.
"""
from __future__ import annotations

import json
import os
import time

from opyt_core.paths import opyt_path, owner_only
from pipeline.sharing import account, client

BACKUP = "pages-backup.json"


def run() -> dict:
    acct = account.load()
    token = acct.token or account.pending_token()
    if token is None:
        return {"status": "nothing_owed"}
    try:
        pages = client.export_pages(acct._replace(token=token))
    except client.Failed as e:
        return {"status": "error", "message": f"the reader views were not copied: {e}"}
    path = opyt_path(BACKUP)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"copied_at": time.time(), "pages": pages}))
    owner_only(tmp)
    os.replace(tmp, path)
    return {"status": "ok", "pages": len(pages),
            "comments": sum(len(p["comments"]) for p in pages)}
