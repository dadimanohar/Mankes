"""Saved settings. The API key is stored only if the user ticks 'Remember key on this PC'."""
from __future__ import annotations

import json
import os

DEFAULTS = {"provider": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "", "api_key": "",
            "remember_key": False, "share_samples": False, "use_ai": True}


def _path() -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    folder = os.path.join(base, "DataPrepStudio")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "settings.json")


def load() -> dict:
    cfg = dict(DEFAULTS)
    try:
        with open(_path(), "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save(cfg: dict) -> None:
    out = dict(cfg)
    if not out.get("remember_key"):
        out["api_key"] = ""
    try:
        with open(_path(), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    except OSError:
        pass
