import streamlit as st

from src.utils.config import get_disclaimer

st.set_page_config(page_title="About", page_icon="ℹ️", layout="wide")
st.title("ℹ️ About")
st.warning(get_disclaimer())

st.markdown(
    """
### What this is
A student/portfolio project demonstrating an end-to-end healthcare-analytics
pipeline: OCR → structured extraction → validation → ML risk screening →
explainability → dashboard.

### What this is NOT
- Not a diagnostic tool.
- Not clinically validated.
- Not a replacement for a doctor, lab, or qualified healthcare professional.

### Tech stack
Streamlit · Pandas/NumPy · OpenCV/Pillow · PyMuPDF · Tesseract OCR ·
scikit-learn · XGBoost · SHAP · SQLite (SQLAlchemy, MySQL-portable) · Plotly

### Privacy
- Uploaded files are processed in a temporary location and deleted after extraction —
  the original file is never stored.
- Only extracted parameters and prediction results are saved to the local database.
- No patient names or other directly-identifying fields are collected.
- Use **History → Delete ALL history** at any time to remove all saved records.

### Limitations
See the **Home** page and each model's card on **Model Information** for
dataset provenance and honestly-reported evaluation metrics.
"""
)
