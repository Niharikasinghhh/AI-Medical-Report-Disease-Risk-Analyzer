"""
src/ocr/pdf_extractor.py

Handles the PDF branch of section 4's pipeline:

    Upload PDF -> does it contain selectable text? ->
        yes: PyMuPDF text extraction
        no:  render pages to images -> OpenCV preprocessing -> Tesseract OCR

The original uploaded file is only ever opened for reading; nothing in
this module writes back to it (section 4: "Do not modify the original
uploaded file").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pymupdf as fitz  # PyMuPDF (the `fitz` import name is deprecated upstream)
from PIL import Image
import io

from src.ocr.image_processor import preprocess_image
from src.ocr.ocr_engine import run_ocr
from src.utils.logger import get_logger, friendly_error

logger = get_logger(__name__)

# A PDF page is treated as "has selectable text" if it yields at least this
# many non-whitespace characters via PyMuPDF's text layer. Below this, we
# assume it's a scanned image and fall back to OCR. Configurable constant
# rather than a magic number buried in logic (spec rule #13).
_MIN_TEXT_CHARS_PER_PAGE = 20
_RENDER_DPI_ZOOM = 300 / 72  # render at ~300 DPI for OCR quality


@dataclass
class PdfExtractionResult:
    text: str
    used_ocr: bool
    pages_processed: int
    warnings: List[str] = field(default_factory=list)


def extract_text_from_pdf(file_path: str) -> PdfExtractionResult:
    """Extract text from a PDF, using the native text layer when present
    and falling back to OCR per-page otherwise (mixed documents are
    supported: each page is judged independently).
    """
    warnings: List[str] = []
    all_text: List[str] = []
    used_ocr = False

    try:
        doc = fitz.open(file_path)
    except Exception as exc:  # corrupted / unreadable PDF
        raise RuntimeError(
            friendly_error("The PDF file could not be opened. It may be corrupted or password-protected.", exc)
        )

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            native_text = page.get_text("text") or ""

            if len(native_text.strip()) >= _MIN_TEXT_CHARS_PER_PAGE:
                all_text.append(native_text)
                continue

            # Scanned page: render to an image and OCR it.
            used_ocr = True
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(_RENDER_DPI_ZOOM, _RENDER_DPI_ZOOM))
                img_bytes = pix.tobytes("png")
                pil_image = Image.open(io.BytesIO(img_bytes))
                processed = preprocess_image(pil_image)
                ocr_result = run_ocr(processed)
                all_text.append(ocr_result.text)
                if ocr_result.mean_confidence < 60:
                    warnings.append(
                        f"Page {page_index + 1}: low OCR confidence ({ocr_result.mean_confidence:.0f}%). "
                        "Please verify extracted values carefully."
                    )
            except Exception as exc:
                warnings.append(f"Page {page_index + 1}: OCR failed for this page and was skipped.")
                logger.exception(f"OCR failed on page {page_index + 1} of {file_path}")
    finally:
        doc.close()

    full_text = "\n".join(all_text)
    if not full_text.strip():
        warnings.append("No text could be extracted from this PDF.")

    return PdfExtractionResult(
        text=full_text,
        used_ocr=used_ocr,
        pages_processed=len(all_text),
        warnings=warnings,
    )
