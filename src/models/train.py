
"""
Heart and other disease model training pipeline.

Handles class imbalance using balanced class weights,
compares Logistic Regression, Random Forest and XGBoost,
and prioritizes F2-score during model selection.
"""

from __future__ import annotations

import json
import sys
import datetime as dt
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import sklearn
import xgboost

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix,
    make_scorer,
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.preprocessing.feature_engineering import get_model_registry
from src.utils.config import get_config, PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)

VERSION = "2.0"


def dataset_path(model_name):
    short_name = model_name.replace("_risk", "").replace("_disease", "")
    return (
        PROJECT_ROOT
        / get_config()["paths"]["dataset_directory"]
        / f"{short_name}.csv"
    )


def model_directory(model_name):
    short_name = model_name.replace("_risk", "").replace("_disease", "")
    path = (
        PROJECT_ROOT
        / get_config()["paths"]["model_directory"]
        / short_name
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_candidates(features, positive_weight):

    def make_preprocessor():
        return ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]),
                    features,
                )
            ]
        )

    candidates = {
        "LogisticRegression": Pipeline([
            ("pre", make_preprocessor()),
            ("clf", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),

        "RandomForest": Pipeline([
            ("pre", make_preprocessor()),
            ("clf", RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=2,
            )),
        ]),
    }

    if HAS_XGBOOST:
        candidates["XGBoost"] = Pipeline([
            ("pre", make_preprocessor()),
            ("clf", XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                scale_pos_weight=positive_weight,
                n_jobs=2,
            )),
        ])

    return candidates


PARAM_GRIDS = {
    "LogisticRegression": {
        "clf__C": [0.1, 1.0],
    },

    "RandomForest": {
        "clf__n_estimators": [120],
        "clf__max_depth": [None, 10],
    },

    "XGBoost": {
        "clf__n_estimators": [120],
        "clf__max_depth": [3],
        "clf__learning_rate": [0.05],
    },
}


def train_model(model_name):

    registry = {
        model["name"]: model
        for model in get_model_registry()
    }

    if model_name not in registry:
        raise ValueError(
            f"Model '{model_name}' is not defined in config.yaml."
        )

    features = registry[model_name]["required_features"]
    path = dataset_path(model_name)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing = [
        col for col in features + ["target"]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    X = df[features].copy()
    y = df["target"].copy()

    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary values 0 and 1, without missing values."
        )

    counts = y.value_counts()

    if len(counts) != 2 or counts.min() < 5:
        raise ValueError(
            "Both target classes need at least five records for stratified training."
        )

    print("\nTARGET DISTRIBUTION")
    print(counts)
    print("\nCLASS PERCENTAGES")
    print((counts / len(y) * 100).round(2))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    class_counts = y_train.value_counts()
    positive_weight = class_counts[0] / class_counts[1]

    print(f"\nPositive class weight: {positive_weight:.3f}")

    candidates = build_candidates(features, positive_weight)

    f2_scorer = make_scorer(fbeta_score, beta=2, zero_division=0)

    comparison = []
    fitted_models = {}

    cv_folds = min(3, int(class_counts.min()))

    for name, pipeline in candidates.items():

        print(f"\nTraining {name}...")

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=PARAM_GRIDS[name],
            scoring=f2_scorer,
            cv=cv_folds,
            n_jobs=2,
            refit=True,
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        fitted_models[name] = best_model

        predictions = best_model.predict(X_test)
        probabilities = best_model.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test, predictions)
            ),
            "precision": float(
                precision_score(y_test, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, predictions, zero_division=0)
            ),
            "f1": float(
                f1_score(y_test, predictions, zero_division=0)
            ),
            "f2": float(
                fbeta_score(y_test, predictions, beta=2, zero_division=0)
            ),
            "roc_auc": float(
                roc_auc_score(y_test, probabilities)
            ),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).tolist(),
            "cv_f2": float(search.best_score_),
            "best_parameters": search.best_params_,
        }

        comparison.append(metrics)

        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-score:  {metrics['f1']:.4f}")
        print(f"F2-score:  {metrics['f2']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    # Select using cross-validation F2, not test-set performance.
    best_row = max(comparison, key=lambda row: row["cv_f2"])
    best_name = best_row["model"]
    best_model = fitted_models[best_name]

    directory = model_directory(model_name)

    joblib.dump(best_model, directory / "model.pkl")

    metadata = {
        "model_name": model_name,
        "algorithm": best_name,
        "version": VERSION,
        "training_dataset": path.name,
        "features": features,
        "training_date": dt.datetime.now().isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
        },
        "selection_metric": "Cross-validation F2-score",
        "class_weighting": "Balanced",
        "metrics": best_row,
        "comparison": comparison,
        "notes": (
            "Educational screening model. Not clinically validated. "
            "Performance must be independently validated before use."
        ),
    }

    with open(directory / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, default=str)

    with open(directory / "feature_config.json", "w", encoding="utf-8") as file:
        json.dump({"features": features}, file, indent=2)

    print("\n" + "=" * 45)
    print(f"BEST MODEL: {best_name}")
    print(f"CV F2-SCORE: {best_row['cv_f2']:.4f}")
    print(f"TEST RECALL: {best_row['recall']:.4f}")
    print(f"MODEL SAVED: {directory}")
    print("=" * 45)


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python -m src.models.train <model_name>")
        sys.exit(1)

    train_model(sys.argv[1])
