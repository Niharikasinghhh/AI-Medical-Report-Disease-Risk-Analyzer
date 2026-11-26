"""Post-training smoke checks for the five disease models."""
from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.model_registry import load_model
from src.models.predict import run_prediction
from src.preprocessing.feature_engineering import get_model_registry
from src.extraction.aliases import resolve_alias

def main():
    registry = get_model_registry()
    assert len(registry) == 5, "Expected five disease models"
    alias_checks = {
        "HbA1c level": "hba1c",
        "Blood glucose level": "glucose",
        "TotChol": "cholesterol",
        "sysBP": "blood_pressure_systolic",
        "HGB": "hemoglobin",
        "SC": "creatinine",
        "BU": "bun",
        "Alamine Aminotransferase": "alt",
        "Alkaline Phosphotase": "alp",
    }
    for raw, expected in alias_checks.items():
        assert resolve_alias(raw) == expected, (raw, resolve_alias(raw))
    for definition in registry:
        name = definition["name"]
        short = name.replace("_risk", "").replace("_disease", "")
        dataset = pd.read_csv(ROOT / "datasets" / f"{short}.csv")
        assert "target" in dataset.columns
        assert set(dataset["target"].dropna().unique()).issubset({0, 1})
        model = load_model(name)
        assert model.features == definition["required_features"]
        assert set(model.features).issubset(dataset.columns)
        values = {}
        for feature in model.features:
            col = pd.to_numeric(dataset[feature], errors="coerce")
            median = col.median()
            values[feature] = float(median) if pd.notna(median) else 0.0
        result = run_prediction(model, values)
        assert result.prediction_label
        metadata_path = ROOT / "trained_models" / short / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["metrics"]["confusion_matrix"]
        print(f"PASS {name}: {len(dataset)} rows, {len(model.features)} features, {result.prediction_label}")
    print("All five model smoke checks passed.")

if __name__ == "__main__":
    main()
