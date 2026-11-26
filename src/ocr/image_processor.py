"""
src/ocr/image_processor.py

Modular OCR preprocessing pipeline (section 4):

    Original Image -> Resize -> Grayscale -> Denoising ->
    Adaptive Threshold -> (ready for OCR)

Each step is its own function so the pipeline can be reordered, tested, or
partially reused (e.g. the PDF page-rendering branch reuses this exact
pipeline). Operates on an in-memory copy — the caller's original image
object is never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

# Target so very small phone photos get upscaled and very large scans get
# downscaled — Tesseract's accuracy degrades at both extremes.
_TARGET_WIDTH = 1800


def _pil_to_cv(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def resize(cv_image: np.ndarray, target_width: int = _TARGET_WIDTH) -> np.ndarray:
    height, width = cv_image.shape[:2]
    if width == 0:
        return cv_image
    scale = target_width / width
    if 0.9 <= scale <= 1.1:  # already close enough; avoid pointless resampling
        return cv_image
    new_size = (target_width, max(1, int(height * scale)))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(cv_image, new_size, interpolation=interpolation)


def to_grayscale(cv_image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)


def denoise(gray_image: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray_image, h=10, templateWindowSize=7, searchWindowSize=21)


def adaptive_threshold(gray_image: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=15,
    )


@dataclass
class PreprocessedImage:
    array: np.ndarray  # ready for pytesseract


def preprocess_image(image: Image.Image) -> PreprocessedImage:
    """Run the full modular pipeline on a Pillow image and return an
    array ready for OCR. The caller's `image` object is untouched."""
    cv_image = _pil_to_cv(image)
    cv_image = resize(cv_image)
    gray = to_grayscale(cv_image)
    denoised = denoise(gray)
    thresholded = adaptive_threshold(denoised)
    return PreprocessedImage(array=thresholded)
