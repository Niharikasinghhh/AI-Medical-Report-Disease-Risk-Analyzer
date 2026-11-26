import pandas as pd
import streamlit as st

from src.database.service import save_parameters
from src.preprocessing.validation import check_plausible_range
from src.preprocessing.feature_engineering import get_model_registry
from src.utils.config import get_disclaimer

st.set_page_config(page_title="Extracted Parameters", page_icon="🧪", layout="wide")
st.title("🧪 Extracted Parameters")
st.warning(get_disclaimer())

cleaned = st.session_state.get("cleaned_parameters", [])

if cleaned:
    st.markdown("### Report-Extracted Values")
    st.caption("Review OCR results and correct any mistakes before screening.")
    df = pd.DataFrame(cleaned)
    display_cols = ["label_raw", "name", "value", "unit", "confidence", "status", "note"]
    for col in display_cols:
        if col not in df.columns:
            df[col] = ""
    display_df = df[display_cols].rename(columns={
        "label_raw": "Label (as found)", "name": "Recognized Parameter",
        "value": "Value", "unit": "Unit", "confidence": "Confidence",
        "status": "Status", "note": "Note",
    })
    edited_df = st.data_editor(
        display_df, num_rows="dynamic", use_container_width=True,
        disabled=["Recognized Parameter", "Label (as found)"],
        key="parameters_editor",
    )
    if st.button("Save corrections"):
        updated = []
        for i, row in edited_df.iterrows():
            original = cleaned[i] if i < len(cleaned) else {}
            value = row["Value"]
            numeric_value = None if pd.isna(value) or str(value).strip() == "" else float(value)
            range_check = check_plausible_range(row["Recognized Parameter"], numeric_value)
            updated.append({
                **original,
                "value": numeric_value,
                "unit": row["Unit"],
                "status": "Valid" if range_check.is_plausible else "Manual Verification Required",
                "note": range_check.message,
                "source": "manual" if numeric_value != original.get("value") else original.get("source", "ocr"),
            })
        st.session_state["cleaned_parameters"] = updated
        report_id = st.session_state.get("current_report_id")
        if report_id:
            save_parameters(report_id, [{
                "name": u["name"], "value": u["value"], "unit": u["unit"],
                "original_value": u.get("original_value"),
                "original_unit": u.get("original_unit"),
                "source": u.get("source", "manual"),
                "confidence": u.get("confidence", "unknown"),
            } for u in updated])
        st.success("Corrections saved.")
else:
    st.info("No report-extracted parameters recognized yet. You can still enter values manually below.")

st.markdown("---")
st.markdown("### Manual Model Parameters")
st.caption(
    "These fields are aligned with the exact features used by the five trained models. "
    "Enter values from a real report where available; leave unknown fields blank. "
    "Do not guess medical values."
)

labels = {
    "age": "Age (years)",
    "bmi": "BMI",
    "hba1c": "HbA1c (%)",
    "glucose": "Blood glucose (mg/dL)",
    "sex": "Sex",
    "cholesterol": "Total cholesterol (mg/dL)",
    "blood_pressure_systolic": "Systolic blood pressure (mmHg)",
    "smoking_status": "Current smoker",
    "hemoglobin": "Hemoglobin (g/dL)",
    "rbc": "RBC count",
    "hematocrit": "Hematocrit (%)",
    "mcv": "MCV (fL)",
    "mch": "MCH (pg)",
    "mchc": "MCHC (g/dL)",
    "creatinine": "Serum creatinine (mg/dL)",
    "bun": "Blood urea (mg/dL)",
    "bilirubin": "Total bilirubin (mg/dL)",
    "alt": "ALT / SGPT (U/L)",
    "ast": "AST / SGOT (U/L)",
    "alp": "Alkaline phosphatase (U/L)",
    "albumin": "Albumin (g/dL)",
    "total_protein": "Total protein (g/dL)",
}
registry = get_model_registry()
features = []
for model in registry:
    for feature in model["required_features"]:
        if feature not in features:
            features.append(feature)

manual = st.session_state.get("manual_fields", {})
with st.form("manual_model_parameters"):
    cols = st.columns(3)
    pending = {}
    for idx, feature in enumerate(features):
        col = cols[idx % 3]
        with col:
            label = labels.get(feature, feature.replace("_", " ").title())
            current = manual.get(feature)
            if feature == "sex":
                options = ["", "Female", "Male"]
                if current in options:
                    default = str(current)
                elif str(current).strip() in ("0", "0.0"):
                    default = "Female"
                elif str(current).strip() in ("1", "1.0"):
                    default = "Male"
                else:
                    default = ""
                pending[feature] = st.selectbox(
                    label, options, index=options.index(default),
                    key=f"manual_{feature}",
                )
            elif feature == "smoking_status":
                options = ["", "Never / Former", "Current"]
                default = "Current" if str(current).strip().lower() in ("1", "current", "yes", "true") else (
                    "Never / Former" if current is not None else ""
                )
                pending[feature] = st.selectbox(
                    label, options, index=options.index(default),
                    key=f"manual_{feature}",
                )
            else:
                pending[feature] = st.text_input(
                    label,
                    value="" if current is None else str(current),
                    placeholder="Leave blank if unknown",
                    key=f"manual_{feature}",
                )
    submitted = st.form_submit_button("Save manual parameters", type="primary")

if submitted:
    saved = dict(manual)
    invalid = []
    for feature, value in pending.items():
        if feature == "sex":
            if value == "Female":
                saved[feature] = 0.0
            elif value == "Male":
                saved[feature] = 1.0
            else:
                saved[feature] = None
        elif feature == "smoking_status":
            if value == "Current":
                saved[feature] = 1.0
            elif value == "Never / Former":
                saved[feature] = 0.0
            else:
                saved[feature] = None
        else:
            if str(value).strip() == "":
                saved[feature] = None
            else:
                try:
                    saved[feature] = float(value)
                except ValueError:
                    invalid.append(labels.get(feature, feature))
    if invalid:
        st.error("Please enter numeric values for: " + ", ".join(invalid))
    else:
        st.session_state["manual_fields"] = saved
        st.success("Manual parameters saved. Continue to Risk Screening.")

st.markdown("---")
st.markdown("### Model feature checklist")
for model in registry:
    st.write(
        f"**{model['name'].replace('_', ' ').title()}:** "
        + ", ".join(labels.get(f, f) for f in model["required_features"])
    )
