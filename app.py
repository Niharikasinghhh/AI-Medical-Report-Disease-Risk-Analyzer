"""
app.py

Entry point for the AI Medical Report Disease Risk Analyzer.

Run with:
    streamlit run app.py

This file only handles page config, global styling, session-state
initialization, and the disclaimer banner. Each dashboard page in
`pages/` handles its own step of the pipeline (section 19).
"""

from __future__ import annotations

import streamlit as st

from src.database.db import init_db
from src.utils.config import get_config, get_disclaimer

st.set_page_config(
    page_title="AI Medical Report Disease Risk Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    defaults = {
        "current_report_id": None,
        "extracted_text": "",
        "cleaned_parameters": [],   # list[CleanedParameter]-shaped dicts
        "manual_fields": {},        # age, sex, bmi, etc.
        "screening_results": {},    # model_name -> ScreeningResult-shaped dict
        "ocr_warnings": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_disclaimer() -> None:
    st.warning(get_disclaimer())


def main() -> None:
    init_db()
    _init_session_state()
    config = get_config()

    st.title(f"🩺 {config['app']['name']}")
    st.caption(
        "Educational ML portfolio project — upload a lab report, verify the extracted "
        "values, and view project-defined risk-screening results."
    )
    render_disclaimer()

    st.markdown("---")
    st.subheader("How this works")
    st.markdown(
        """
1. **Upload** a lab report (PDF, image, or CSV) on the **Upload Report** page.
2. **Verify** the automatically extracted parameters — OCR is not perfect, so review is required.
3. **Run screening** on the **Risk Screening** page to see project-defined risk categories for
   the disease models that have enough data available.
4. Check **Model Explanation** to see which factors influenced a given model's output,
   and **Model Information** for each model's training data, version, and evaluation metrics.

Use the sidebar to navigate between pages.
        """
    )

    st.markdown("---")
    st.caption(
        "This tool never diagnoses, and every risk category shown is a project-defined "
        "bucket around a model's estimated probability — not a clinical threshold."
    )


if __name__ == "__main__":
    main()
