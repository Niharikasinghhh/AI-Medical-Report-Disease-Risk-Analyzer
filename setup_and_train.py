"""
Prepare disease-specific model tables from the five supplied original CSVs,
then train all five models. Missing feature values are retained for the
training pipeline's median imputer; rows are not discarded just because a
single lab value is absent.
"""
from pathlib import Path
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"

def read_source(name, **kwargs):
    path = DATA / f"{name}_source.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing source dataset: {path}")
    return pd.read_csv(path, **kwargs)

def numeric(series):
    return pd.to_numeric(series, errors="coerce")

def save_clean(out, filename, target_name="target"):
    out = out.replace([float("inf"), -float("inf")], float("nan"))
    out = out.dropna(subset=[target_name])
    out = out[out[target_name].isin([0, 1])]
    out.to_csv(DATA / filename, index=False)
    print(
        f"{filename}: {len(out):,} rows; "
        f"positive={int(out[target_name].sum()):,}; "
        f"negative={int((out[target_name] == 0).sum()):,}; "
        f"missing feature cells={int(out.drop(columns=[target_name]).isna().sum().sum()):,}",
        flush=True,
    )

def prepare_diabetes():
    df = read_source("diabetes").drop_duplicates()
    required = ["age", "bmi", "HbA1c_level", "blood_glucose_level", "diabetes"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Diabetes CSV missing columns: {missing}")
    out = pd.DataFrame({
        "age": numeric(df["age"]),
        "bmi": numeric(df["bmi"]),
        "hba1c": numeric(df["HbA1c_level"]),
        "glucose": numeric(df["blood_glucose_level"]),
        "target": numeric(df["diabetes"]),
    })
    save_clean(out, "diabetes.csv")

def prepare_heart():
    df = pd.read_csv(DATA / "heart_raw.csv").drop_duplicates()
    required = ["age", "male", "totChol", "sysBP", "BMI", "glucose", "currentSmoker", "TenYearCHD"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Framingham CSV missing columns: {missing}")
    out = pd.DataFrame({
        "age": numeric(df["age"]),
        "sex": numeric(df["male"]),
        "cholesterol": numeric(df["totChol"]),
        "blood_pressure_systolic": numeric(df["sysBP"]),
        "bmi": numeric(df["BMI"]),
        "glucose": numeric(df["glucose"]),
        "smoking_status": numeric(df["currentSmoker"]),
        "target": numeric(df["TenYearCHD"]),
    })
    save_clean(out, "heart.csv")

def prepare_anemia():
    df = read_source("anemia").drop_duplicates()
    required = ["RBC", "HGB", "HCT", "MCV", "MCH", "MCHC", "Diagnosis"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Anemia CSV missing columns: {missing}")
    diagnosis = df["Diagnosis"].astype(str).str.strip().str.lower()
    # Binary screening task: healthy controls vs explicitly named anemia diagnoses.
    # Other conditions (e.g. leukemia and thrombocytopenia) are excluded.
    keep = diagnosis.eq("healthy") | diagnosis.str.contains("anemia", regex=False)
    df = df.loc[keep].copy()
    diagnosis = diagnosis.loc[df.index]
    out = pd.DataFrame({
        "hemoglobin": numeric(df["HGB"]),
        "rbc": numeric(df["RBC"]),
        "hematocrit": numeric(df["HCT"]),
        "mcv": numeric(df["MCV"]),
        "mch": numeric(df["MCH"]),
        "mchc": numeric(df["MCHC"]),
        "target": (diagnosis != "healthy").astype(int),
    })
    save_clean(out, "anemia.csv")

def prepare_kidney():
    df = read_source("kidney").drop_duplicates()
    required = ["sc", "bu", "hemo", "bgr", "classification"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kidney CSV missing columns: {missing}")
    label = df["classification"].astype(str).str.strip().str.lower()
    out = pd.DataFrame({
        "creatinine": numeric(df["sc"]),
        "bun": numeric(df["bu"]),
        "hemoglobin": numeric(df["hemo"]),
        "glucose": numeric(df["bgr"]),
        "target": label.map({"ckd": 1, "notckd": 0, "not ckd": 0}),
    })
    save_clean(out, "kidney.csv")

def prepare_liver():
    df = read_source("liver").drop_duplicates()
    mapping = {
        "Total_Bilirubin": "bilirubin",
        "Alamine_Aminotransferase": "alt",
        "Aspartate_Aminotransferase": "ast",
        "Alkaline_Phosphotase": "alp",
        "Albumin": "albumin",
        "Total_Protiens": "total_protein",
        "Dataset": "target",
    }
    missing = [c for c in mapping if c not in df.columns]
    if missing:
        raise ValueError(f"Liver CSV missing columns: {missing}")
    out = pd.DataFrame({new: df[old] for old, new in mapping.items()})
    for col in mapping.values():
        out[col] = numeric(out[col])
    # Indian Liver Patient Dataset convention: 1 = liver disease, 2 = no disease.
    out["target"] = out["target"].map({1: 1, 2: 0})
    save_clean(out, "liver.csv")

def main():
    DATA.mkdir(exist_ok=True)
    prepare_diabetes()
    prepare_heart()
    prepare_anemia()
    prepare_kidney()
    prepare_liver()
    models = [
        "diabetes_risk", "heart_disease_risk", "anemia_risk",
        "kidney_disease_risk", "liver_disease_risk"
    ]
    for model in models:
        print(f"\n===== TRAINING {model} =====", flush=True)
        subprocess.check_call([sys.executable, "-m", "src.models.train", model], cwd=ROOT)
    print("\nAll five models trained. Restart Streamlit to load the new models.")

if __name__ == "__main__":
    main()
