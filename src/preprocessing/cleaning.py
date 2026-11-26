"""
src/preprocessing/cleaning.py

Glues together extraction + range validation into the single call the
Streamlit pages use. Keeping this orchestration here (rather than in a
page file) keeps OCR/extraction/validation testable in isolation while
still giving the UI one simple function to call.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.extraction.parameter_extractor import ExtractedParameter
from src.preprocessing.validation import check_plausible_range


@dataclass
class CleanedParameter:
    name: str
    label_raw: str
    value: float | None
    unit: str | None
    original_value: str
    original_unit: str | None
    confidence: str  # high | low
    status: str      # "Valid" | "Manual Verification Required" | "Unparsed"
    note: str | None
    source: str


def clean_parameters(extracted: list[ExtractedParameter]) -> list[CleanedParameter]:
    cleaned: list[CleanedParameter] = []

    for p in extracted:
        note = p.review_reason
        status = "Valid"

        if p.value is None:
            status = "Unparsed"
        elif p.flagged_for_review:
            status = "Manual Verification Required"
        else:
            range_check = check_plausible_range(p.name, p.value)
            if not range_check.is_plausible:
                status = "Manual Verification Required"
                note = range_check.message

        cleaned.append(
            CleanedParameter(
                name=p.name,
                label_raw=p.label_raw,
                value=p.value,
                unit=p.unit,
                original_value=p.original_value,
                original_unit=p.original_unit,
                confidence=p.confidence,
                status=status,
                note=note,
                source=p.source,
            )
        )

    return cleaned
