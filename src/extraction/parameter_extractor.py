"""
src/extraction/parameter_extractor.py

Turns raw report text (from OCR or a native PDF text layer) into a list
of structured, extracted parameters (section 5).

Approach: line-by-line contextual matching. We only treat a number as a
medical parameter when it appears on a line alongside a recognized label
(via aliases.py) — this deliberately avoids "every number in the
document is a lab value" (section 5's explicit warning).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional

from src.extraction.aliases import resolve_alias
from src.extraction.unit_normalizer import normalize

# Matches: <label> : <number>[,number] <optional unit>
# e.g. "Glucose       : 145 mg/dL"  |  "WBC: 8,200"  |  "HbA1c - 6.8 %"

# The number group also accepts single OCR-confusable letters (I, l, O, o, S, B)
# so a misread like "I45" is still captured as a candidate number and can be
# corrected/flagged downstream — rather than silently failing to match the line.
_LINE_PATTERN = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 /\-]{1,40}?)\s*[:\-]\s*"
    r"([0-9IlOoSB][0-9,\.IlOoSB]*)\s*"
    r"([A-Za-z%/µ0-9\^]{0,15})?\s*$"
)

# Common OCR misreads inside numbers: letter-for-digit confusions.
_OCR_DIGIT_FIXES = {"I": "1", "l": "1", "O": "0", "o": "0", "S": "5", "B": "8"}


@dataclass
class ExtractedParameter:
    name: str
    label_raw: str
    original_value: str
    original_unit: Optional[str]
    value: Optional[float]
    unit: Optional[str]
    confidence: str  # "high" | "low"
    source: str = "ocr"
    flagged_for_review: bool = False
    review_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _try_parse_number(raw: str) -> tuple[Optional[float], bool]:
    """Try to parse a number as-is; if that fails, attempt a conservative
    OCR-error correction and return (value, was_corrected)."""
    cleaned = raw.replace(",", "").strip()
    try:
        return float(cleaned), False
    except ValueError:
        pass

    corrected = "".join(_OCR_DIGIT_FIXES.get(ch, ch) for ch in cleaned)
    try:
        return float(corrected), True
    except ValueError:
        return None, False


def extract_parameters_from_text(text: str) -> list[ExtractedParameter]:
    results: list[ExtractedParameter] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = _LINE_PATTERN.match(line)
        if not match:
            continue

        label_raw, number_raw, unit_raw = match.groups()
        canonical = resolve_alias(label_raw)
        if canonical is None:
            continue  # not a parameter we recognize; skip rather than guess

        value, was_corrected = _try_parse_number(number_raw)
        if value is None:
            results.append(
                ExtractedParameter(
                    name=canonical,
                    label_raw=label_raw.strip(),
                    original_value=number_raw,
                    original_unit=unit_raw or None,
                    value=None,
                    unit=None,
                    confidence="low",
                    flagged_for_review=True,
                    review_reason="Could not parse a valid number for this value.",
                )
            )
            continue

        norm = normalize(canonical, value, unit_raw or None)

        confidence = "low" if was_corrected or norm.flagged_for_review else "high"
        review_reason = norm.reason
        if was_corrected:
            review_reason = (review_reason + " " if review_reason else "") + (
                "Value required an OCR digit correction — please verify against the original report."
            )

        # If the unit couldn't be normalized (missing/unrecognized), we still
        # surface the raw parsed number rather than discarding it — it's
        # flagged for manual verification, not silently converted (section 6),
        # but a human reviewer needs to see *something* to correct.
        display_value = norm.normalized_value if norm.normalized_value is not None else value
        display_unit = norm.normalized_unit if norm.normalized_unit is not None else (unit_raw or None)

        results.append(
            ExtractedParameter(
                name=canonical,
                label_raw=label_raw.strip(),
                original_value=number_raw,
                original_unit=unit_raw or None,
                value=display_value,
                unit=display_unit,
                confidence=confidence,
                flagged_for_review=was_corrected or norm.flagged_for_review,
                review_reason=review_reason,
            )
        )

    return _deduplicate(results)


def _deduplicate(results: list[ExtractedParameter]) -> list[ExtractedParameter]:
    """If the same parameter appears more than once (duplicate line, or a
    report echoing a value twice), keep the highest-confidence occurrence
    and note the rest — mirrors section 7's 'detect duplicate parameters'."""
    best_by_name: dict[str, ExtractedParameter] = {}
    for r in results:
        existing = best_by_name.get(r.name)
        if existing is None:
            best_by_name[r.name] = r
            continue
        rank = {"high": 2, "low": 1}
        if rank.get(r.confidence, 0) > rank.get(existing.confidence, 0):
            best_by_name[r.name] = r
    return list(best_by_name.values())



def extract_parameters_from_csv_row(row: dict) -> list[ExtractedParameter]:
    """Extract numeric and categorical medical parameters from one CSV row."""
    results = []

    for raw_label, raw_value in row.items():
        if raw_value is None or str(raw_value).strip() == "":
            continue

        canonical = resolve_alias(str(raw_label))
        if canonical is None:
            continue

        value_str = str(raw_value).strip()
        normalized_text = value_str.lower().strip()

        # Convert categorical sex values to the model's numeric encoding.
        if canonical == "sex":
            sex_mapping = {
                "male": 1.0, "m": 1.0, "1": 1.0,
                "female": 0.0, "f": 0.0, "0": 0.0
            }
            value = sex_mapping.get(normalized_text)

        # Convert smoking categories to current smoker: 1, non-current: 0.
        elif canonical == "smoking_status":
            smoking_mapping = {
                "yes": 1.0, "current": 1.0,
                "current smoker": 1.0, "1": 1.0,
                "no": 0.0, "never": 0.0,
                "never smoker": 0.0, "former": 0.0,
                "former smoker": 0.0, "not current": 0.0,
                "non-smoker": 0.0, "non smoker": 0.0, "0": 0.0
            }
            value = smoking_mapping.get(normalized_text)

        else:
            unit_match = re.search(
                r"([A-Za-z%/µ0-9^]+)$", value_str
            )
            number_part = re.sub(
                r"[A-Za-z%/µ^]+$", "", value_str
            ).strip()

            value, was_corrected = _try_parse_number(number_part)

        if value is None:
            results.append(
                ExtractedParameter(
                    name=canonical,
                    label_raw=str(raw_label),
                    original_value=value_str,
                    original_unit=None,
                    value=None,
                    unit=None,
                    confidence="low",
                    source="csv",
                    flagged_for_review=True,
                    review_reason="Unrecognized or invalid parameter value."
                )
            )
            continue

        norm = normalize(canonical, value, None)

        results.append(
            ExtractedParameter(
                name=canonical,
                label_raw=str(raw_label),
                original_value=value_str,
                original_unit=None,
                value=norm.normalized_value if norm.normalized_value is not None else value,
                unit=norm.normalized_unit,
                confidence="low" if norm.flagged_for_review else "high",
                source="csv",
                flagged_for_review=norm.flagged_for_review,
                review_reason=norm.reason
            )
        )

    return _deduplicate(results)