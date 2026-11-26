"""
src/utils/validators.py

File-level validation for uploaded medical reports (section 3 of the spec).

We deliberately do NOT trust the file extension alone — we peek at the
file's actual magic bytes ("file signature") to catch a mislabeled or
corrupted upload before it reaches the OCR pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.utils.config import get_config

# Minimal magic-byte signatures for the formats we support. This is not a
# full MIME-sniffing library, but it is enough to catch "renamed .exe to
# .pdf" style problems without adding a heavy dependency.
_SIGNATURES = {
    ".pdf": [b"%PDF-"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
}


@dataclass
class ValidationResult:
    is_valid: bool
    reason: Optional[str] = None


def validate_upload(file_path: str, original_filename: str) -> ValidationResult:
    """Validate an uploaded file: extension, size, emptiness, and (for
    binary formats) a magic-byte check. CSV is validated separately by
    the extraction layer since "is this really a CSV" is a parsing
    question, not a signature question.
    """
    config = get_config()
    allowed_ext = set(config["uploads"]["allowed_extensions"])
    max_size_bytes = config["uploads"]["max_file_size_mb"] * 1024 * 1024

    path = Path(file_path)
    ext = Path(original_filename).suffix.lower()

    if ext not in allowed_ext:
        return ValidationResult(False, f"Unsupported file type '{ext}'. Allowed: {sorted(allowed_ext)}")

    if not path.exists():
        return ValidationResult(False, "Uploaded file could not be found on the server.")

    size = path.stat().st_size
    if size == 0:
        return ValidationResult(False, "The uploaded file is empty.")

    if size > max_size_bytes:
        return ValidationResult(
            False,
            f"File is too large ({size / (1024 * 1024):.1f} MB). "
            f"Maximum allowed is {config['uploads']['max_file_size_mb']} MB.",
        )

    signatures = _SIGNATURES.get(ext)
    if signatures:
        try:
            with open(path, "rb") as f:
                header = f.read(16)
        except OSError:
            return ValidationResult(False, "The file could not be read. It may be corrupted.")

        if not any(header.startswith(sig) for sig in signatures):
            return ValidationResult(
                False,
                f"The file's content does not match a valid {ext} file. "
                "It may be corrupted or mislabeled.",
            )

    return ValidationResult(True)
