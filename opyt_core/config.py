"""
opyt_core/config.py

Resolves config/settings.yaml — the publishing address (`service_url`) and the template first-run
setup copies.

Resolution order: explicit $OPYT_CONFIG, then user-local ~/.opyt/settings.yaml (written by
first-run bootstrap), then the repo's packaged example (config/settings.example.yaml).

A key no reader asks for (an older install's `llm_backends`, `vision` or `openrouter` blocks) is
read as plain YAML and ignored.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .paths import opyt_home

REPO_ROOT = Path(__file__).resolve().parent.parent
# Shipped template (generic placeholders).
_REPO_CONFIG = REPO_ROOT / "config" / "settings.example.yaml"


def config_path() -> Path:
    """The active settings.yaml, in the resolution order above."""
    if env := os.environ.get("OPYT_CONFIG"):
        return Path(env).expanduser()
    user = opyt_home() / "settings.yaml"
    if user.exists():
        return user
    return _REPO_CONFIG


def settings() -> dict:
    with open(config_path()) as f:
        return yaml.safe_load(f) or {}
