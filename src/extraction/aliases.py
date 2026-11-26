"""
src/extraction/aliases.py

Maps the many real-world spellings labs use for the same parameter to one
canonical internal name (section 5). This list is deliberately explicit
and reviewable rather than "clever" fuzzy-matching, because silently
matching the wrong parameter in a medical context is worse than failing
to extract it at all.

Add new aliases here as you encounter real report formats — do not scatter
alias strings across other modules.
"""

from __future__ import annotations

# canonical_name -> list of strings that should map to it (matched
# case-insensitively, whitespace-normalized).
PARAMETER_ALIASES: dict[str, list[str]] = {
    "glucose": [
        "glucose", "blood glucose", "fasting glucose", "random glucose",
        "fbs", "rbs", "plasma glucose", "blood glucose level", "bgr",
    ],
    "hba1c": [
        "hba1c", "a1c", "glycated hemoglobin", "glycosylated hemoglobin", "hba1c level",
    ],
    "cholesterol": [
        "cholesterol", "total cholesterol", "serum cholesterol", "totchol",
    ],
    "hdl": ["hdl", "hdl cholesterol", "high density lipoprotein"],
    "ldl": ["ldl", "ldl cholesterol", "low density lipoprotein"],
    "triglycerides": ["triglycerides", "tg"],
    "hemoglobin": ["hemoglobin", "haemoglobin", "hb", "hgb", "hemo"],
    "rbc": ["rbc", "red blood cell count", "red blood cells", "erythrocyte count"],
    "wbc": ["wbc", "white blood cell count", "white blood cells", "leukocyte count", "total leukocyte count", "tlc"],
    "platelets": ["platelets", "platelet count", "plt"],
    "hematocrit": ["hematocrit", "haematocrit", "hct", "pcv", "packed cell volume"],
    "mcv": ["mcv", "mean corpuscular volume"],
    "mch": ["mch", "mean corpuscular hemoglobin"],
    "mchc": ["mchc", "mean corpuscular hemoglobin concentration"],
    "creatinine": ["creatinine", "serum creatinine", "creatinine level", "sc"],
    "bun": ["bun", "blood urea nitrogen", "urea nitrogen", "blood urea", "bu"],
    "egfr": ["egfr", "estimated gfr", "estimated glomerular filtration rate"],
    "alt": ["alt", "sgpt", "alanine aminotransferase", "alamine aminotransferase"],
    "ast": ["ast", "sgot", "aspartate aminotransferase"],
    "alp": ["alp", "alkaline phosphatase", "alkaline phosphotase"],
    "bilirubin": ["bilirubin", "total bilirubin", "serum bilirubin"],
    "albumin": ["albumin", "serum albumin"],
    "total_protein": ["total protein", "serum total protein", "total protiens"],
    # non-lab, manually-entered fields (section 9)
    "age": ["age"],
    "sex": ["sex", "gender"],
    "bmi": ["bmi", "body mass index"],
    "blood_pressure_systolic": ["systolic bp", "systolic blood pressure", "bp systolic", "sysbp"],
    "blood_pressure_diastolic": ["diastolic bp", "diastolic blood pressure", "bp diastolic"],
    "smoking_status": ["smoking status", "smoker", "current smoker", "currentsmoker"],
    "family_history": ["family history"],
}



def normalize_label(raw_label: str) -> str:
    """Normalize CSV headers and medical report labels."""
    cleaned = str(raw_label).replace("\ufeff", "").strip().lower()
    cleaned = cleaned.replace("_", " ").replace("-", " ")
    return " ".join(cleaned.split())


def resolve_alias(raw_label: str) -> str | None:
    """Resolve common CSV and medical report labels."""
    cleaned = normalize_label(raw_label)

    for canonical, variants in PARAMETER_ALIASES.items():
        normalized_variants = {
            normalize_label(alias) for alias in variants
        }

        # Also recognize canonical names such as smoking_status.
        normalized_variants.add(normalize_label(canonical))

        if cleaned in normalized_variants:
            return canonical

    return None
