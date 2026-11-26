"""
src/models/predict.py

Section 15/16: runs a trained pipeline against collected features and
turns the raw probability into a neutral, clearly-labeled screening
result. Category thresholds come from config.yaml (risk_thresholds) and
are always displayed as project-defined, never as clinical cutoffs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.models.model_registry import LoadedModel
from src.utils.config import get_config


@dataclass
class ScreeningResult:
    model_name: str
    model_version: str
    algorithm: str
    prediction_label: str
    probability: Optional[float]
    risk_category: str


def _categorize(probability: float) -> str:
    thresholds = get_config()["risk_thresholds"]

    if probability <= thresholds["low_max"]:
        return "Low"

    if probability <= thresholds["moderate_max"]:
        return "Moderate"

    return "Elevated"


def run_prediction(
    model: LoadedModel,
    feature_values: dict[str, float]
) -> ScreeningResult:

    # Make a copy so we don't modify the original values
    values = dict(feature_values)

    # ---------------------------------------------------------
    # Convert categorical values to the numeric encoding used
    # by the Framingham training source: male/current smoker = 1,
    # female/non-current smoker = 0.
    # ---------------------------------------------------------
    if "sex" in values:
        sex = str(values["sex"]).strip().lower()
        if sex in ("female", "f"):
            values["sex"] = 0.0
        elif sex in ("male", "m"):
            values["sex"] = 1.0
        else:
            values["sex"] = float(values["sex"])

    if "smoking_status" in values:
        smoking = str(values["smoking_status"]).strip().lower()
        if smoking in ("never", "former", "non-smoker", "non smoker", "no", "false", "0", "0.0"):
            values["smoking_status"] = 0.0
        elif smoking in ("current", "smoker", "yes", "true", "1", "1.0"):
            values["smoking_status"] = 1.0
        else:
            values["smoking_status"] = float(values["smoking_status"])

    # ---------------------------------------------------------
    # Convert all remaining model inputs to numeric values
    # ---------------------------------------------------------

    for feature in model.features:
        if feature in values:
            try:
                values[feature] = float(values[feature])
            except (ValueError, TypeError):
                pass

    # Create the one-row dataframe expected by the ML pipeline
    row = pd.DataFrame(
        [{feature: values[feature] for feature in model.features}]
    )

    # ---------------------------------------------------------
    # Generate probability if the trained model supports it
    # ---------------------------------------------------------

    if hasattr(model.pipeline, "predict_proba"):
        probability = float(
            model.pipeline.predict_proba(row)[0][1]
        )
    else:
        probability = None

    # ---------------------------------------------------------
    # Convert probability into the project's risk category
    # ---------------------------------------------------------

    if probability is not None:
        category = _categorize(probability)
        label = f"{category} Risk"

    else:
        raw_pred = model.pipeline.predict(row)[0]

        category = "Elevated" if raw_pred == 1 else "Low"
        label = f"{category} Risk"

    # ---------------------------------------------------------
    # Return result
    # ---------------------------------------------------------

    return ScreeningResult(
        model_name=model.name,
        model_version=model.version,
        algorithm=model.algorithm,
        prediction_label=label,
        probability=probability,
        risk_category=category,
    )