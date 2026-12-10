"""
pipeline/oracles/sources/inputs.py — what a document worker loads once from its context: the
stored image reads (`kb/image_reads.py`), which each worker holds in its own context (each web
pool thread has its own).
"""

from __future__ import annotations

from opyt_core.paths import opyt_home
from pipeline.kb.image_reads import load_image_cache
from pipeline.worker.quota_loop.source import Context


def image_cache(ctx: Context) -> dict:
    """This worker's stored image reads, loaded once: nothing writes them any more."""
    if "images" not in ctx.cache:
        ctx.cache["images"] = load_image_cache(opyt_home())
    return ctx.cache["images"]
