"""
pipeline/kb/image_reads.py — the chart reads stored before Opyt stopped reading images, put back
on every render so a stored atom keeps the text it was written with.

Opyt reads no image (ruled 2026-12-05, docs/plans/2026-12-05-remove-openrouter.md). Until then a
model read each image once into `<home>/image_descriptions.json`, keyed by image URL: a chart's
extraction, or `not_chart` with no text. Nothing writes that file now. A render still attaches
what it holds, because re-walked pages and re-saved posts render again: without the stored read,
a post with a chart would hash differently from its atom and be rewritten without its
`*Image:*` line. A missing file is an empty cache, and an image with no stored read renders as
the bare image.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urljoin

from .ingest_common import looks_like_image_url

# The entry modes whose long-form pages carried their images' reads: an Oracle's own blog or
# Substack, and what the user saved. Any other page renders its images bare, as it always did.
_PAGE_IMAGES_READ = frozenset({"oracle-footprint", "user-saved"})

# Markdown image: ![alt](target). Relative targets resolve against `base_url`; non-image targets
# are filtered by `looks_like_image_url`.
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")

# A read splices in as `"\n*Image:* {text}"` on one line, so it stays beside its image.
_WS_RUN = re.compile(r"\s*\n\s*")

# An image inlined as base64 (`![alt](data:image/…;base64,…)`): its bytes would be stored and
# indexed as text (seen on vitalik.eth.limo and sakana.ai), so it is replaced by its alt text.
_DATA_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(data:[^)\s]*\)")

# A chart read's conversational lead-in ("Here's a detailed extraction of ...:"), stripped as it
# was when the read was made. Anchored and bounded, so real content with a colon never matches.
_LEAD_IN = re.compile(r"\A\s*Here(?:'s|’s|\s+is)\s+[^:\n]{0,120}:\s*", re.I)

# Kinds stored before reads were charts-only. A `document` was an OCR transcription and is never
# replayed; a `photo` had no text.
_LEGACY_KINDS = {"photo": "not_chart", "document": None}


def load_image_cache(state_dir: Path) -> dict:
    """The stored reads, by image URL; empty when the file is absent."""
    cache_path = state_dir / "image_descriptions.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    return {}


def _stored(entry) -> tuple[str, str] | None:
    """A stored entry → `(text, kind)`, or None for one that is not replayed (a bare string, a
    transcription, an unknown kind)."""
    if not isinstance(entry, dict):
        return None
    kind = entry.get("kind")
    kind = _LEGACY_KINDS.get(kind, kind)
    if kind not in ("chart", "not_chart"):
        return None
    return (_LEAD_IN.sub("", entry.get("text") or "") if kind == "chart" else ""), kind


def photos(norm: dict) -> list[dict]:
    """The still-image media items of a normalized tweet (`extendedEntities.media`)."""
    media = (norm.get("extendedEntities") or {}).get("media") or norm.get("media") or []
    return [m for m in media if isinstance(m, dict) and m.get("type") == "photo"]


def attach_cached(norm: dict, cache: dict) -> None:
    """Put the stored reads on a tweet's photos and its quoted tweet's, in place: `description`
    for the renderer (`*Image:* …`) and `media_read` ({kind, substance}) for `media_substance`. A
    photo with no stored read is left as it is."""
    for node in (norm, norm.get("quoted_tweet")):
        if not isinstance(node, dict):
            continue
        for m in photos(node):
            url = m.get("media_url_https") or m.get("url", "")
            read = _stored(cache.get(url)) if url else None
            if read is None:
                continue
            text, kind = read
            if text:
                m["description"] = text
            m["media_read"] = {"kind": kind, "substance": kind == "chart"}


def splice_markdown_images(md: str, cache: dict, *, entry_mode: str,
                           base_url: str | None = None) -> str:
    """A markdown body (Substack, blog) with each image's stored chart read spliced in after it,
    as `\\n*Image:* {text}`, on a page whose entry mode carried reads (`_PAGE_IMAGES_READ`). A
    base64 `data:` image is replaced by its alt text on every page."""
    text = _DATA_IMAGE_RE.sub(lambda m: m.group(1), md or "")
    if entry_mode not in _PAGE_IMAGES_READ:
        return text
    out: list[str] = []
    last = 0
    for m in _MD_IMAGE_RE.finditer(text):
        out.append(text[last:m.start()])
        url = urljoin(base_url, m.group(1)) if base_url else m.group(1)
        read = _stored(cache.get(url)) if looks_like_image_url(url) else None
        desc = _WS_RUN.sub(" ", read[0]).strip() if read else ""
        out.append(f"{m.group(0)}\n*Image:* {desc}" if desc else m.group(0))
        last = m.end()
    out.append(text[last:])
    return "".join(out)
