# AI Medical Report Disease Risk Analyzer

An educational, end-to-end ML pipeline that takes an uploaded medical/lab
report (PDF, image, or CSV), extracts lab parameters via OCR, lets you
verify/correct them, and runs project-trained risk-screening models with
explainability — all through a Streamlit dashboard.

> **Important:** This application is an educational ML screening tool and
> does not provide a medical diagnosis. Results should not be used for
> self-diagnosis or treatment decisions. Please consult a qualified
> healthcare professional for proper interpretation of medical reports.

---

## Features

- **Multi-format ingestion**: PDF (native-text or scanned), JPG/PNG, CSV
- **OCR pipeline**: PyMuPDF for text-layer PDFs, OpenCV preprocessing +
  Tesseract for scanned pages/images
- **Alias-based extraction**: only recognized lab-parameter labels are
  extracted — no "grab every number on the page"
- **Unit normalization**: explicit, validated conversion tables only;
  unknown units are flagged for manual review, never silently converted
- **Human-in-the-loop verification**: every extracted value is editable
  before it's used for screening
- **Five disease-risk models**: diabetes, heart disease, anemia, kidney
  disease, liver disease — each trained by comparing Logistic Regression,
  Random Forest, and XGBoost, with the winner picked by cross-validated
  ROC-AUC (and recall/sensitivity reported prominently)
- **Insufficient Data handling**: a model refuses to guess — if a required
  feature is missing, it says so and lists exactly what's missing
- **Explainability**: SHAP feature contributions (falls back to built-in
  feature importance if SHAP can't run for a given estimator)
- **History**: local SQLite log of past analyses, with a one-click "delete
  all history"
- **Privacy-conscious**: original uploaded files are never persisted —
  only extracted parameters and predictions are stored, and no
  patient-identifying fields are collected

## Architecture

```
Medical Report (PDF/Image/CSV)
        │
        ▼
File Validation  (src/utils/validators.py)
        │
        ▼
OCR / Text Extraction  (src/ocr/)
        │
        ▼
Medical Parameter Extraction  (src/extraction/)
        │
        ▼
Data Cleaning & Validation  (src/preprocessing/)
        │
        ▼
Unit Normalization  (src/extraction/unit_normalizer.py)
        │
        ▼
Missing Value / Feature Check  (src/preprocessing/feature_engineering.py)
        │
        ▼
ML Models  (src/models/)  →  Diabetes / Heart / Anemia / Kidney / Liver
        │
        ▼
Risk Scores + Prediction  (src/models/predict.py)
        │
        ▼
Explainability  (src/explainability/explainer.py)
        │
        ▼
Streamlit Dashboard  (app.py, pages/)
        │
        ▼
SQLite (src/database/) — portable to MySQL via config.yaml
```

## Tech stack

Streamlit · Pandas/NumPy · OpenCV/Pillow · PyMuPDF · Tesseract OCR ·
scikit-learn · XGBoost · SHAP · SQLAlchemy (SQLite, MySQL-portable) · Plotly

## Project structure

```
ai_medical_report_analyzer/
├── app.py
├── pages/                    # Streamlit multi-page dashboard
├── src/
│   ├── ocr/                  # PDF/image extraction + Tesseract wrapper
│   ├── extraction/           # aliases, parameter extraction, unit normalization
│   ├── preprocessing/        # cleaning, range validation, feature checks
│   ├── models/               # train / predict / evaluate / registry
│   ├── explainability/       # SHAP + fallback feature importance
│   ├── database/             # SQLAlchemy models, engine, service layer
│   └── utils/                # config, logging, file validators
├── datasets/                 # put your labeled CSVs here (not included)
├── trained_models/           # populated by src/models/train.py
├── tests/                    # dataset and model smoke checks
├── config.yaml
├── requirements.txt
└── .env.example
```

## Installation

Use Python 3.11 or 3.12. The pinned scikit-learn/XGBoost versions match the included trained model artifacts.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, run `setup_windows.bat` once to install dependencies (it skips retraining when the included models exist), then run `run_windows.bat` to launch Streamlit.

### Installing Tesseract OCR (required for image/scanned-PDF OCR)

- **Ubuntu/Debian**: `sudo apt install tesseract-ocr`
- **macOS**: `brew install tesseract`
- **Windows**: install from the [UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki),
  then set `TESSERACT_PATH` in `.env` (or `ocr.tesseract_path` in
  `config.yaml`) to the installed `tesseract.exe` path.

## Dataset preparation and provenance

The supplied `setup_and_train.py` prepares the five original source CSVs kept in
`datasets/` and writes the model-ready files `diabetes.csv`, `heart.csv`,
`anemia.csv`, `kidney.csv`, and `liver.csv`.

| Model | Source data | Model-ready rows after cleaning | Features |
|---|---|---:|---|
| Diabetes | Diabetes Prediction CSV (100,000 raw rows) | 96,146 | age, BMI, HbA1c, blood glucose |
| Heart | Framingham Heart Study (4,240 raw rows) | 4,240 | age, sex, cholesterol, systolic BP, BMI, glucose, smoking |
| Anemia | CBC diagnosis dataset (1,281 raw rows) | 1,105 | hemoglobin, RBC, hematocrit, MCV, MCH, MCHC |
| Kidney | Chronic Kidney Disease dataset (400 raw rows) | 400 | creatinine, BUN, hemoglobin, glucose |
| Liver | Indian Liver Patient Records (583 raw rows) | 570 | ALT, AST, ALP, bilirubin, albumin, total protein |

Counts are produced by the included preparation script. Exact duplicate source
rows are removed. Missing feature values in heart and kidney datasets are
retained and imputed inside the training pipeline; no medical values are
fabricated. The anemia task retains Healthy controls and diagnoses explicitly
containing "anemia"; leukemia and thrombocytopenia rows are excluded from this
binary anemia task. See `DATASET_AUDIT.md` for exact feature mappings, target
definitions, source URLs and limitations.

All five original CSVs supplied for this project are retained in
`datasets/original_kaggle_csvs/`. The Framingham source is also available as
`datasets/heart_raw.csv`; the other sources are available as
`datasets/<disease>_source.csv`. The models use only the explicitly listed
subset of original dataset columns, mapped to canonical parameter names.

## Model training

Run the Windows setup script (`setup_windows.bat`) or, from an activated
environment:

```bash
python setup_and_train.py
```

The preparation script validates source columns and target labels before
writing model-ready CSVs. It then trains all five models. No missing
medical values are fabricated. The diabetes model uses four available
features (80% of the previous five input fields); the kidney model uses
four available features because the supplied CKD data does not provide a
reliable systolic blood-pressure measurement or eGFR.


```bash
python -m src.models.train diabetes_risk
python -m src.models.train heart_disease_risk
python -m src.models.train anemia_risk
python -m src.models.train kidney_disease_risk
python -m src.models.train liver_disease_risk
```

Each run trains and compares Logistic Regression, Random Forest, and
XGBoost inside a single leakage-safe `Pipeline` (impute → scale →
estimator, fit only on the training fold), selects the best model by
cross-validated ROC-AUC, and writes to `trained_models/<name>/`:
`model.pkl`, `metadata.json` (algorithm, version, full metric comparison,
training date), and `feature_config.json`.

A model that hasn't been trained yet shows **"Model not yet trained"** in
the dashboard rather than a fabricated prediction.

## Running the application

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## Example workflow

1. **Upload Report** → drop in a PDF/image/CSV lab report
2. **Extracted Parameters** → review the editable table; OCR misreads are
   flagged "Manual Verification Required" rather than silently trusted;
   fill in any manual, non-report fields (age, sex, BMI, etc.)
3. **Risk Screening** → click **Analyze Report**; each of the five models
   shows a project-defined risk category, "Insufficient Data", or "Model
   not yet trained"
4. **Model Explanation** → pick a completed prediction to see its
   SHAP/feature-importance breakdown
5. **Model Information** → see exactly which dataset, algorithm, version,
   and metrics back each trained model
6. **History** → review or delete past analyses

## ML evaluation

Every trained model's comparison table (Accuracy, Precision, Recall, F1,
ROC-AUC, confusion matrix) is saved verbatim to `metadata.json` and shown
on the **Model Information** page — nothing is summarized away or
cherry-picked. Recall is reported prominently because, in a screening
context, false negatives are usually the costlier error.

## Testing

After running `setup_and_train.py`, run:

```bash
python tests/smoke_test.py
python tests/explainability_smoke.py
```

The smoke checks verify the five prepared dataset schemas, model feature
order, saved model artifacts, prediction pipeline, and SHAP explanations.

## Privacy

- Uploaded files are written to a temporary path for processing only and
  deleted immediately after extraction — the original file is never
  stored.
- Only extracted parameters and prediction results are persisted, in a
  local SQLite database (`data_storage/app.db`).
- No patient names or other directly-identifying fields are collected.
- **History → Delete ALL history** removes everything at any time.
- To migrate to MySQL later, change only `database.url` in `config.yaml`
  (e.g. `mysql+pymysql://user:pass@host/db`) and install the driver —
  the SQLAlchemy models and service layer don't change.

## Medical safety disclaimer

This is a portfolio/educational project. No model here is clinically
validated. Risk categories (Low/Moderate/Elevated) are project-defined
buckets around a model's estimated probability, documented in
`config.yaml` under `risk_thresholds` — they are not diagnostic
thresholds. Reference ranges, where shown, come from the lab's own report
rather than a hard-coded "universal" range, since normal ranges vary by
lab, method, age, sex, and other factors.

## Limitations

- OCR accuracy depends heavily on scan/photo quality; always verify
  extracted values.
- The alias/regex-based label matching is deliberately conservative — it
  will sometimes miss an unusually formatted label rather than risk a
  wrong extraction.
- Models are only as good as the dataset you train them on; none are
  bundled, and none are claimed to generalize to real clinical
  populations.

## Future improvements

LLM-based report summarization, FHIR/DICOM integration, cloud deployment,
user authentication, doctor/patient dashboards, emailed PDF reports,
model monitoring and drift detection, multi-language OCR, mobile app.


For the final Windows run sequence and validation notes, see `FINAL_HANDOFF.md`.
