
"""
src/extraction/unit_normalizer.py

Section 6: Converts recognized units into the project's internal
normalized unit using explicitly defined conversion factors.

Unknown or unsupported units are flagged for manual verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


_UNIT_RULES: dict[str, dict] = {
    "glucose": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "mmol/l": (18.0182, 0.0),
        },
    },
    "cholesterol": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "mmol/l": (38.67, 0.0),
        },
    },
    "hdl": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "mmol/l": (38.67, 0.0),
        },
    },
    "ldl": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "mmol/l": (38.67, 0.0),
        },
    },
    "triglycerides": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "mmol/l": (88.57, 0.0),
        },
    },
    "creatinine": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "umol/l": (0.0113, 0.0),
            "µmol/l": (0.0113, 0.0),
        },
    },
    "hemoglobin": {
        "normalized_unit": "g/dL",
        "conversions": {
            "g/dl": (1.0, 0.0),
            "g/l": (0.1, 0.0),
        },
    },
    "hba1c": {
        "normalized_unit": "%",
        "conversions": {
            "%": (1.0, 0.0),
        },
    },
    "wbc": {
        "normalized_unit": "cells/uL",
        "conversions": {
            "cells/ul": (1.0, 0.0),
            "10^3/ul": (1000.0, 0.0),
            "k/ul": (1000.0, 0.0),
            "k/µl": (1000.0, 0.0),
            "10^3/µl": (1000.0, 0.0),
            "/mm3": (1.0, 0.0),
        },
    },
    "platelets": {
        "normalized_unit": "cells/uL",
        "conversions": {
            "cells/ul": (1.0, 0.0),
            "10^3/ul": (1000.0, 0.0),
            "k/ul": (1000.0, 0.0),
            "k/µl": (1000.0, 0.0),
            "10^3/µl": (1000.0, 0.0),
            "/mm3": (1.0, 0.0),
        },
    },
    "bun": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
        },
    },
    "bilirubin": {
        "normalized_unit": "mg/dL",
        "conversions": {
            "mg/dl": (1.0, 0.0),
            "umol/l": (0.0585, 0.0),
            "µmol/l": (0.0585, 0.0),
        },
    },
    "albumin": {
        "normalized_unit": "g/dL",
        "conversions": {
            "g/dl": (1.0, 0.0),
            "g/l": (0.1, 0.0),
        },
    },
    "total_protein": {
        "normalized_unit": "g/dL",
        "conversions": {
            "g/dl": (1.0, 0.0),
            "g/l": (0.1, 0.0),
        },
    },
}


@dataclass
class NormalizationResult:
    parameter: str
    original_value: float
    original_unit: Optional[str]
    normalized_value: Optional[float]
    normalized_unit: Optional[str]
    flagged_for_review: bool
    reason: Optional[str] = None


def _clean_unit(unit: str) -> str:
    return unit.strip().lower().replace(" ", "")


def normalize(
    parameter: str,
    value: float,
    unit: Optional[str],
) -> NormalizationResult:

    rules = _UNIT_RULES.get(parameter)

    if rules is None:
        return NormalizationResult(
            parameter=parameter,
            original_value=value,
            original_unit=unit,
            normalized_value=value,
            normalized_unit=unit,
            flagged_for_review=False,
        )

    if not unit:
        return NormalizationResult(
            parameter=parameter,
            original_value=value,
            original_unit=unit,
            normalized_value=None,
            normalized_unit=None,
            flagged_for_review=True,
            reason="No unit was detected for this value.",
        )

    cleaned_unit = _clean_unit(unit)
    conversion = rules["conversions"].get(cleaned_unit)

    if conversion is None:
        return NormalizationResult(
            parameter=parameter,
            original_value=value,
            original_unit=unit,
            normalized_value=None,
            normalized_unit=None,
            flagged_for_review=True,
            reason=(
                f"Unit '{unit}' is not a recognized/validated "
                f"unit for {parameter}."
            ),
        )

    factor, offset = conversion
    normalized_value = round(value * factor + offset, 4)

    return NormalizationResult(
        parameter=parameter,
        original_value=value,
        original_unit=unit,
        normalized_value=normalized_value,
        normalized_unit=rules["normalized_unit"],
        flagged_for_review=False,
    )
