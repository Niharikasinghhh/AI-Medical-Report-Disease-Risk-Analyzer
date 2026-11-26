"""
src/utils/config.py

Central configuration loader.

Every module in this project reads settings through `get_config()` instead
of hard-coding paths, thresholds, or file limits. Values come from
`config.yaml`, and any matching environment variable (or `.env` file, if
python-dotenv is installed) overrides the YAML value. This lets the same
codebase run unchanged in development, in a Docker container, or on a
teammate's machine with different paths.
"""

from __future__ import annotations

import os
import functools
from pathlib import Path
from typing import Any, Dict

import yaml

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Maps environment variable names to dotted config keys they override.
_ENV_OVERRIDES = {
    "DATABASE_URL": "database.url",
    "TESSERACT_PATH": "ocr.tesseract_path",
    "MODEL_DIRECTORY": "paths.model_directory",
    "UPLOAD_DIRECTORY": "paths.upload_directory",
    "MAX_FILE_SIZE_MB": "uploads.max_file_size_mb",
}


def _set_dotted(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = d
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


@functools.lru_cache(maxsize=1)
def get_config() -> Dict[str, Any]:
    """Load config.yaml once per process, apply env overrides, return dict.

    Cached with lru_cache so repeated calls (from every module) are cheap.
    Call `get_config.cache_clear()` in tests if you need a fresh read.
    """
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"config.yaml not found at {CONFIG_PATH}. "
            "Copy config.yaml into the project root before running the app."
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    for env_var, dotted_key in _ENV_OVERRIDES.items():
        raw_value = os.getenv(env_var)
        if raw_value is None or raw_value == "":
            continue
        # Numeric-looking overrides get coerced so downstream comparisons work.
        if raw_value.replace(".", "", 1).isdigit():
            raw_value = float(raw_value) if "." in raw_value else int(raw_value)
        _set_dotted(config, dotted_key, raw_value)

    return config


def resolve_path(relative_path: str) -> Path:
    """Resolve a path from config.yaml relative to the project root and
    ensure its parent directory exists (for output paths like DB/uploads).
    """
    path = PROJECT_ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True) if path.suffix else path.mkdir(
        parents=True, exist_ok=True
    )
    return path


def get_disclaimer() -> str:
    return get_config().get("disclaimer", "").strip()
