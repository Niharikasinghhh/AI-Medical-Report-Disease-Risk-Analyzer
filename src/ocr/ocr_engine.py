"""
src/ocr/ocr_engine.py

Thin wrapper around pytesseract that also returns a per-word confidence
score, which the extraction layer uses to decide whether a value needs
"Manual Verification Required" (section 7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pytesseract

from src.ocr.image_processor import PreprocessedImage
from src.utils.config import get_config
from src.utils.logger import friendly_error

_configured_tesseract = False


def _configure_tesseract_path() -> None:
    global _configured_tesseract
    if _configured_tesseract:
        return
    tesseract_path = get_config().get("ocr", {}).get("tesseract_path", "")
    if tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
    _configured_tesseract = True


@dataclass
class OcrResult:
    text: str
    mean_confidence: float  # 0-100, -1 if no confident words detected


def run_ocr(preprocessed: PreprocessedImage) -> OcrResult:
    _configure_tesseract_path()
    lang = get_config().get("ocr", {}).get("language", "eng")

    try:
        text = pytesseract.image_to_string(preprocessed.array, lang=lang)
        data = pytesseract.image_to_data(
            preprocessed.array, lang=lang, output_type=pytesseract.Output.DICT
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            friendly_error(
                "OCR engine (Tesseract) is not installed or not found on this system. "
                "See the README for installation instructions.",
                exc,
            )
        )
    except Exception as exc:
        raise RuntimeError(friendly_error("Text recognition failed on this image.", exc))

    confidences: List[float] = [
        float(c) for c in data.get("conf", []) if c not in ("-1", -1)
    ]
    mean_conf = sum(confidences) / len(confidences) if confidences else -1.0

    return OcrResult(text=text, mean_confidence=mean_conf)
