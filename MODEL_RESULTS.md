# Model training and evaluation results

Models were trained using the five supplied source CSVs and the exact feature mappings documented in `DATASET_AUDIT.md`.

**Protocol:** stratified 80/20 train-test split (random state 42); preprocessing imputation/scaling fitted within training pipelines; Logistic Regression, Random Forest and XGBoost compared; selection by 3-fold cross-validation F2-score. Confusion matrices and full metrics are stored in each model's `trained_models/<disease>/metadata.json`.

## Diabetes — RandomForest

- Dataset: `diabetes.csv`
- Features: glucose, hba1c, bmi, age
- Test accuracy: 0.894
- Precision: 0.450
- Recall: 0.911
- F1: 0.603
- F2: 0.756
- ROC-AUC: 0.975
- Confusion matrix (true rows 0/1, predicted columns 0/1): `[[15648, 1886], [151, 1545]]`

## Heart — LogisticRegression

- Dataset: `heart.csv`
- Features: age, sex, cholesterol, blood_pressure_systolic, bmi, glucose, smoking_status
- Test accuracy: 0.654
- Precision: 0.239
- Recall: 0.581
- F1: 0.339
- F2: 0.452
- ROC-AUC: 0.698
- Confusion matrix (true rows 0/1, predicted columns 0/1): `[[480, 239], [54, 75]]`

## Anemia — RandomForest

- Dataset: `anemia.csv`
- Features: hemoglobin, rbc, hematocrit, mcv, mch, mchc
- Test accuracy: 1.000
- Precision: 1.000
- Recall: 1.000
- F1: 1.000
- F2: 1.000
- ROC-AUC: 1.000
- Confusion matrix (true rows 0/1, predicted columns 0/1): `[[65, 0], [0, 156]]`

## Kidney — RandomForest

- Dataset: `kidney.csv`
- Features: creatinine, bun, hemoglobin, glucose
- Test accuracy: 0.975
- Precision: 0.980
- Recall: 0.980
- F1: 0.980
- F2: 0.980
- ROC-AUC: 0.997
- Confusion matrix (true rows 0/1, predicted columns 0/1): `[[29, 1], [1, 49]]`

## Liver — RandomForest

- Dataset: `liver.csv`
- Features: alt, ast, alp, bilirubin, albumin, total_protein
- Test accuracy: 0.737
- Precision: 0.768
- Recall: 0.901
- F1: 0.830
- F2: 0.871
- ROC-AUC: 0.776
- Confusion matrix (true rows 0/1, predicted columns 0/1): `[[11, 22], [8, 73]]`

## Interpretation cautions

- These are internal held-out test results on small/public teaching datasets, not external clinical validation.
- Anemia's perfect score is suspiciously high and may reflect how the dataset labels relate to the measured CBC values; it must not be presented as evidence of clinical-grade performance.
- Heart disease has modest recall and ROC-AUC; its errors should be discussed honestly.
- Diabetes has high recall but low precision, so it produces many false positives.
- Kidney results come from a very small dataset and test split; estimates are unstable.
- Liver recall is high but false positives are also substantial.
- Probability and Low/Moderate/Elevated labels are educational model outputs, not diagnoses or clinical risk thresholds.
