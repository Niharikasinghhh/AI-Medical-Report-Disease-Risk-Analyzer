import pandas as pd
import plotly.express as px
import streamlit as st

from src.models.model_registry import load_model, is_model_available
from src.preprocessing.feature_engineering import get_model_registry
from src.utils.config import get_config, get_disclaimer

st.set_page_config(page_title="Model Information", page_icon="📋", layout="wide")
st.title("📋 Model Information")
st.warning(get_disclaimer())

thresholds = get_config()["risk_thresholds"]
st.markdown(
    f"""**Project-defined probability bands (not clinical thresholds):**
- Low: probability ≤ {thresholds['low_max']}
- Moderate: probability ≤ {thresholds['moderate_max']}
- Elevated: probability > {thresholds['moderate_max']}
"""
)
st.caption("Model scores are not calibrated clinical probabilities and must not be interpreted as diagnoses.")
st.markdown("---")

for model_def in get_model_registry():
    name = model_def["name"]
    pretty = name.replace("_", " ").title()
    st.subheader(pretty)
    st.caption(f"Required inputs: {', '.join(model_def['required_features'])}")

    if not is_model_available(name):
        st.info(f"Model not trained yet. Run `python setup_and_train.py` from the project folder.")
        st.markdown("---")
        continue

    model = load_model(name)
    st.write(f"**Algorithm:** {model.algorithm}  |  **Version:** {model.version}")
    st.write(f"**Training dataset:** {model.training_dataset}")
    st.caption(model.notes)

    metrics = model.metrics or {}
    metric_keys = ["accuracy", "precision", "recall", "f1", "f2", "roc_auc", "balanced_accuracy"]
    available = {k.replace("_", " ").title(): metrics[k] for k in metric_keys if k in metrics}
    if available:
        st.dataframe(pd.DataFrame([available]), use_container_width=True, hide_index=True)

    cm = metrics.get("confusion_matrix")
    if cm and len(cm) == 2 and all(len(row) == 2 for row in cm):
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"],
        )
        fig = px.imshow(
            cm_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels={"x": "Predicted class", "y": "Actual class", "color": "Count"},
            title="Confusion Matrix — held-out test data",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("TN = top-left · FP = top-right · FN = bottom-left · TP = bottom-right")
    else:
        st.info("Confusion matrix is not available in this model's saved metadata. Retrain the model.")

    comparison = model.metrics
    st.markdown("---")
