"""
src/models/model_registry.py

Loads a trained model pipeline + its metadata.json for a given disease
model name. This module deliberately does NOT fabricate a model if one
hasn't been trained yet (rule #2/#3) — it raises a clear, catchable
`ModelNotAvailableError` so the UI can show "Model not yet trained" rather
than a fake prediction.

A model becomes available by running `src/models/train.py <model_name>`
against a real dataset placed in `datasets/` (see section 11/33 — datasets
are expected to be supplied, not fabricated).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib

from src.utils.config import get_config, PROJECT_ROOT


class ModelNotAvailableError(Exception):
    pass


@dataclass
class LoadedModel:
    name: str
    version: str
    algorithm: str
    pipeline: object  # sklearn Pipeline (preprocessing + estimator)
    features: list[str]
    metrics: dict
    training_dataset: str
    notes: str


def _model_dir(model_name: str) -> Path:
    # e.g. trained_models/diabetes for model_name "diabetes_risk"
    short_name = model_name.replace("_risk", "").replace("_disease", "")
    model_root = PROJECT_ROOT / get_config()["paths"]["model_directory"]
    return model_root / short_name


def load_model(model_name: str) -> LoadedModel:
    directory = _model_dir(model_name)
    pipeline_path = directory / "model.pkl"
    metadata_path = directory / "metadata.json"

    if not pipeline_path.exists() or not metadata_path.exists():
        raise ModelNotAvailableError(
            f"No trained model found for '{model_name}'. "
            f"Train it first with: python -m src.models.train {model_name} "
            f"(requires a labeled dataset in {get_config()['paths']['dataset_directory']}/)."
        )

    pipeline = joblib.load(pipeline_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return LoadedModel(
        name=metadata.get("model_name", model_name),
        version=metadata.get("version", "unknown"),
        algorithm=metadata.get("algorithm", "unknown"),
        pipeline=pipeline,
        features=metadata.get("features", []),
        metrics=metadata.get("metrics", {}),
        training_dataset=metadata.get("training_dataset", "unknown"),
        notes=metadata.get("notes", ""),
    )


def is_model_available(model_name: str) -> bool:
    directory = _model_dir(model_name)
    return (directory / "model.pkl").exists() and (directory / "metadata.json").exists()
