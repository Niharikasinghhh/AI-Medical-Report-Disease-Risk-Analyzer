"""
src/utils/logger.py

Centralized logging.

Rule (see project rule #19 / #22): end users never see raw Python
tracebacks or raw medical report contents. Technical detail goes to a
rotating log file for developers; the UI only ever gets a short, friendly
message via `friendly_error()`.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from src.utils.config import PROJECT_ROOT

_LOG_DIR = PROJECT_ROOT / "logs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)
_LOG_FILE = _LOG_DIR / "app.log"

_configured = False


def get_logger(name: str = "medical_analyzer") -> logging.Logger:
    """Return a module-level logger, configuring handlers exactly once."""
    global _configured
    logger = logging.getLogger(name)

    if not _configured:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        file_handler = RotatingFileHandler(
            _LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.INFO)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.WARNING)

        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _configured = True

    return logger


def friendly_error(user_message: str, exc: Exception | None = None, logger_name: str = "medical_analyzer") -> str:
    """Log the real exception (if any) for developers and return a short,
    non-technical message safe to display in the Streamlit UI.

    Never include exc's raw text in what gets returned to the caller.
    """
    logger = get_logger(logger_name)
    if exc is not None:
        logger.exception(f"{user_message} | technical detail follows")
    else:
        logger.warning(user_message)
    return user_message
