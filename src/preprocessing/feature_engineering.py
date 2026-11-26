"""
src/preprocessing/feature_engineering.py

Section 9: checks whether enough parameters are present to run a given
disease-risk model, without ever inventing a missing value or silently
substituting a default. If required features are missing, the caller is
expected to show "Insufficient Data" and list exactly what's missing.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.config import get_config


@dataclass
class FeatureCheckResult:
    model_name: str
    is_ready: bool
    available_features: dict
    missing_features: list[str]


def get_model_registry() -> list[dict]:
    return get_config()["models"]["registry"]


def check_feature_availability(model_name: str, collected_parameters: dict[str, float]) -> FeatureCheckResult:
    """`collected_parameters` maps canonical parameter name -> value, and
    should include both report-extracted values and any manually entered
    non-report fields (age, sex, BMI, etc.), each clearly tagged by the
    caller as to origin for display purposes.
    """
    registry = {m["name"]: m for m in get_model_registry()}
    model_def = registry.get(model_name)
    if model_def is None:
        raise ValueError(f"Unknown model '{model_name}' — check config.yaml models.registry")

    required = model_def["required_features"]
    available = {k: v for k, v in collected_parameters.items() if k in required and v is not None}
    missing = [f for f in required if f not in available]

    return FeatureCheckResult(
        model_name=model_name,
        is_ready=len(missing) == 0,
        available_features=available,
        missing_features=missing,
    )


def build_feature_vector(model_name: str, collected_parameters: dict[str, float]) -> list[float]:
    """Build an ordered feature vector matching `required_features` order
    in config.yaml — the same order the model's training pipeline expects.
    Raises if called before `check_feature_availability` confirms readiness.
    """
    registry = {m["name"]: m for m in get_model_registry()}
    required = registry[model_name]["required_features"]
    missing = [f for f in required if collected_parameters.get(f) is None]
    if missing:
        raise ValueError(f"Cannot build feature vector — missing: {missing}")
    return [collected_parameters[f] for f in required]
