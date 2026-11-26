# Final handoff — run and demonstrate the project

## What is aligned
The five model schemas in `config.yaml`, the model-ready CSV columns, the training pipeline, manual parameter-entry page and OCR alias dictionary are aligned. See `DATASET_AUDIT.md` for source-to-model mappings.

## Run on Windows
1. Install Python 3.11 or 3.12.
2. Double-click `setup_windows.bat` once. It creates `venv`, installs pinned requirements and skips retraining because trained models are included.
3. Double-click `run_windows.bat`.
4. In Streamlit, use **Upload Report** for one patient's report (PDF/image or a one-row CSV). Do not upload the multi-row Kaggle training files there.
5. Open **Extracted Parameters**, enter values from the report where missing, and save.
6. Open **Risk Screening** and click **Analyze Report**.
7. Open **Model Explanation** for SHAP and **Model Information** for metrics and confusion matrices.

## If you want to retrain
With the project virtual environment active:
```bash
python setup_and_train.py
```
This rebuilds the five model-ready datasets from the original source CSVs and retrains all five disease models. It may take a few minutes.

## Checks performed on this delivered build
- Python syntax compilation: passed.
- Dataset/model schema and prediction smoke test: passed for all five models.
- SHAP explanation smoke test: passed for all five models.
- Model metadata contains held-out metrics and confusion matrices.
- Full Streamlit browser launch was not performed in this build environment; launch it on Windows using `run_windows.bat`.

## Dataset files
Original uploaded Kaggle CSVs are preserved unchanged under `datasets/original_kaggle_csvs/`. Model-ready datasets are in `datasets/`. Source links, target definitions, exact features and limitations are in `DATASET_AUDIT.md` and `datasets/DATA_SOURCES.md`.

This is an educational project, not a diagnostic tool. See `MODEL_RESULTS.md` for performance limitations, especially the small datasets and the anemia model's unusually high held-out score.
