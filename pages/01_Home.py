import streamlit as st

from src.utils.config import get_disclaimer

st.set_page_config(page_title="Home", page_icon="🏠", layout="wide")

st.title("🏠 Home")
st.warning(get_disclaimer())

st.markdown(
    """
### AI Medical Report Disease Risk Analyzer

An educational, end-to-end ML pipeline that:

- Accepts a **PDF, image, or CSV** lab report
- Runs **OCR** (PyMuPDF for text-layer PDFs, Tesseract for scanned pages/images)
- Extracts recognized lab parameters via **alias matching**, not blind number-grabbing
- Lets you **verify and correct** every extracted value before anything is scored
- Runs **project-trained** screening models (Logistic Regression / Random Forest / XGBoost,
  selected by cross-validated ROC-AUC) for five conditions
- Shows **feature-level explanations** (SHAP, or built-in feature importance as a fallback)
- Keeps a local **history** of past analyses, with a one-click delete

Use the sidebar to go to **Upload Report** to get started.
"""
)

with st.expander("Limitations — please read"):
    st.markdown(
        """
- Models are trained on whatever dataset is documented on the **Model Information** page —
  they are **not** claimed to be clinically validated.
- OCR can misread numbers. Always verify extracted values against your original report.
- A model will show **"Insufficient Data"** rather than guess when required fields are missing.
- Risk categories (Low / Moderate / Elevated) are **project-defined buckets**, not diagnostic
  cutoffs, and are documented on the Model Information page.
"""
    )
