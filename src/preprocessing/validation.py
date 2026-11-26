"""
src/preprocessing/validation.py

Section 7: sanity-range checks for extracted values, to catch obviously
impossible numbers (e.g. a decimal point OCR'd away turning 14.5 into
145) WITHOUT auto-correcting them — we only flag, the human decides.

Ranges here are wide "physiologically implausible outside this" bounds
for catching gross errors, not clinical reference ranges (those are
explicitly out of scope per section 20: reference ranges should come
from the lab's own report, not be hard-coded here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# (canonical_name -> (plausible_min, plausible_max)) in the parameter's
# NORMALIZED unit. These exist purely to catch OCR/typo-scale errors.
_PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "glucose": (20, 1000),          # mg/dL
    "hba1c": (3.0, 20.0),           # %
    "cholesterol": (50, 500),       # mg/dL
    "hdl": (5, 150),
    "ldl": (5, 400),
    "triglycerides": (10, 2000),
    "hemoglobin": (2.0, 25.0),      # g/dL
    "wbc": (500, 100000),           # cells/uL
    "platelets": (5000, 1500000),
    "hematocrit": (5, 75),
    "mcv": (40, 150),
    "mch": (10, 50),
    "mchc": (20, 45),
    "creatinine": (0.1, 20.0),      # mg/dL
    "bun": (1, 200),
    "egfr": (1, 200),
    "alt": (1, 2000),
    "ast": (1, 2000),
    "alp": (1, 2000),
    "bilirubin": (0.05, 50),
    "albumin": (0.5, 10),
    "total_protein": (1, 15),
    "bmi": (8, 90),
    "age": (0, 120),
    "blood_pressure_systolic": (50, 300),
    "blood_pressure_diastolic": (30, 200),
}


@dataclass
class RangeCheckResult:
    is_plausible: bool
    message: Optional[str] = None


def check_plausible_range(parameter: str, value: Optional[float]) -> RangeCheckResult:
    if value is None:
        return RangeCheckResult(is_plausible=True)  # nothing to range-check

    bounds = _PLAUSIBLE_RANGES.get(parameter)
    if bounds is None:
        return RangeCheckResult(is_plausible=True)  # no defined bound for this field

    low, high = bounds
    if low <= value <= high:
        return RangeCheckResult(is_plausible=True)

    return RangeCheckResult(
        is_plausible=False,
        message=(
            f"{value} is outside the physiologically plausible range "
            f"({low}-{high}) for this parameter — please verify against the original report."
        ),
    )
