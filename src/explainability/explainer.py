
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.models.model_registry import LoadedModel


@dataclass
class FeatureContribution:
    feature: str
    contribution: float
    method: str = "SHAP"


def explain_prediction(
    model: LoadedModel,
    feature_values: dict[str, float],
) -> list[FeatureContribution]:

    row = pd.DataFrame([
        {feature: feature_values[feature] for feature in model.features}
    ])

    contributions = _try_shap(model, row)

    if contributions is not None:
        return contributions

    return _try_builtin_importance(model, row)


def _try_shap(
    model: LoadedModel,
    row: pd.DataFrame,
) -> Optional[list[FeatureContribution]]:

    try:
        pipeline = model.pipeline
        estimator = pipeline.named_steps["clf"]
        preprocessor = pipeline.named_steps.get("pre")

        transformed = (
            preprocessor.transform(row)
            if preprocessor is not None
            else row.values
        )

        transformed = np.asarray(transformed)

        # Exact additive contributions for Logistic Regression
        if hasattr(estimator, "coef_"):

            coefficients = np.asarray(estimator.coef_)

            if coefficients.shape[0] == 1:
                coefficients = coefficients[0]

            contributions = coefficients * transformed[0]

            if len(contributions) != len(model.features):
                return None

            return [
                FeatureContribution(
                    feature=feature,
                    contribution=float(value),
                    method="SHAP",
                )
                for feature, value in zip(
                    model.features, contributions
                )
            ]

        # SHAP for tree-based models
        import shap

        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(transformed)

        # Compatibility with older SHAP versions
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

        values = np.asarray(shap_values)

        if values.ndim == 3:
            values = values[0, :, -1]

        elif values.ndim == 2:
            values = values[0]

        values = np.asarray(values).flatten()

        if len(values) != len(model.features):
            return None

        return [
            FeatureContribution(
                feature=feature,
                contribution=float(value),
                method="SHAP",
            )
            for feature, value in zip(model.features, values)
        ]

    except Exception:
        return None


def _try_builtin_importance(
    model: LoadedModel,
    row: pd.DataFrame,
) -> list[FeatureContribution]:

    estimator = model.pipeline.named_steps.get(
        "clf", model.pipeline
    )

    importances = getattr(
        estimator, "feature_importances_", None
    )

    if importances is not None:

        values = np.asarray(importances).flatten()
        method = "Feature Importance"

    else:

        coefficients = getattr(estimator, "coef_", None)

        if coefficients is not None:

            values = np.abs(
                np.asarray(coefficients)
            ).flatten()

            method = "Coefficient Magnitude"

        else:

            values = np.zeros(len(model.features))
            method = "Feature Importance Unavailable"

    if len(values) != len(model.features):
        values = np.resize(values, len(model.features))

    return [
        FeatureContribution(
            feature=feature,
            contribution=float(value),
            method=method,
        )
        for feature, value in zip(model.features, values)
    ]


def contributions_to_bars(
    contributions: list[FeatureContribution],
    max_width: int = 10,
) -> list[tuple[str, str]]:

    if not contributions:
        return []

    max_abs = max(
        abs(item.contribution)
        for item in contributions
    ) or 1.0

    bars = []

    for item in sorted(
        contributions,
        key=lambda x: abs(x.contribution),
        reverse=True,
    ):

        filled = max(
            1,
            round(abs(item.contribution) / max_abs * max_width),
        )

        bars.append((item.feature, "█" * filled))

    return bars
