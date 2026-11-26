from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.database.service import get_history
from src.models.model_registry import load_model, is_model_available
from src.preprocessing.feature_engineering import get_model_registry
from src.utils.config import get_disclaimer

st.set_page_config(page_title="Analytics Dashboard", page_icon="📊", layout="wide")
st.title("📊 Screening Analytics Dashboard")
st.caption("Interactive overview of saved screening activity and model performance.")
st.warning(get_disclaimer())

history = get_history(limit=500)
model_defs = get_model_registry()

# Flatten saved predictions into an analysis table.
rows = []
for report in history:
    for pred in report.get("predictions", []):
        rows.append({
            "Report ID": report.get("id"),
            "Report": report.get("filename"),
            "Date": report.get("upload_time"),
            "Extraction": report.get("extraction_status"),
            "Disease Model": pred.get("model_name", "").replace("_", " ").title(),
            "Result": pred.get("prediction"),
            "Probability": pred.get("probability"),
        })
activity = pd.DataFrame(rows)

available_models = []
metric_rows = []
for definition in model_defs:
    name = definition["name"]
    if is_model_available(name):
        model = load_model(name)
        metrics = model.metrics or {}
        available_models.append({
            "Disease Model": name.replace("_", " ").title(),
            "Algorithm": model.algorithm,
            "Version": model.version,
            "Dataset": model.training_dataset,
        })
        metric_rows.append({
            "Disease Model": name.replace("_", " ").title(),
            "Algorithm": model.algorithm,
            "Accuracy": metrics.get("accuracy"),
            "Precision": metrics.get("precision"),
            "Recall": metrics.get("recall"),
            "F1-score": metrics.get("f1"),
            "ROC-AUC": metrics.get("roc_auc"),
        })

total_reports = len(history)
total_predictions = len(activity)
unique_models = activity["Disease Model"].nunique() if not activity.empty else 0
elevated = int(activity["Result"].astype(str).str.contains("Elevated", case=False, na=False).sum()) if not activity.empty else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Saved reports", total_reports)
k2.metric("Screening results", total_predictions)
k3.metric("Disease models used", unique_models)
k4.metric("Elevated-risk results", elevated)

st.markdown("---")
left, right = st.columns([1.2, 1])
with left:
    st.subheader("Screening results by disease")
    if not activity.empty:
        model_options = ["All"] + sorted(activity["Disease Model"].dropna().unique().tolist())
        selected_model = st.selectbox("Filter disease model", model_options)
        filtered = activity if selected_model == "All" else activity[activity["Disease Model"] == selected_model]
        counts = filtered.groupby(["Disease Model", "Result"]).size().reset_index(name="Count")
        fig = px.bar(counts, x="Disease Model", y="Count", color="Result",
                     barmode="group", text="Count", title="Saved outcomes by disease")
        fig.update_layout(legend_title_text="Screening result", xaxis_title="", yaxis_title="Number of results")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No saved screening results yet. Upload a report, run Risk Screening, and save results to populate this chart.")

with right:
    st.subheader("Risk category distribution")
    if not activity.empty:
        dist = activity["Result"].fillna("Unknown").value_counts().rename_axis("Risk category").reset_index(name="Count")
        fig = px.pie(dist, names="Risk category", values="Count", hole=0.55)
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Risk distribution will appear after you save screening results.")

st.markdown("---")
st.subheader("Model performance comparison")
metrics_df = pd.DataFrame(metric_rows)
if not metrics_df.empty:
    numeric_metrics = [c for c in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
                       if c in metrics_df.columns and metrics_df[c].notna().any()]
    if numeric_metrics:
        metric_choice = st.selectbox("Choose evaluation metric", numeric_metrics, key="metric_choice")
        plot_df = metrics_df[["Disease Model", metric_choice]].dropna()
        fig = px.bar(plot_df, x="Disease Model", y=metric_choice, color="Disease Model",
                     text_auto=".3f", title=f"{metric_choice} across trained models")
        fig.update_yaxes(range=[0, 1])
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=metric_choice)
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
else:
    st.info("No trained model metadata is available.")

st.markdown("---")
st.subheader("Recent screening history")
if not activity.empty:
    display = activity.sort_values("Date", ascending=False).head(50)
    st.dataframe(display, use_container_width=True, hide_index=True)
    csv = display.to_csv(index=False).encode("utf-8")
    st.download_button("Download displayed screening history (CSV)", csv,
                       file_name="screening_history.csv", mime="text/csv")
else:
    st.info("History is empty. The dashboard updates automatically as you run screenings.")

with st.expander("Trained model overview"):
    if available_models:
        st.dataframe(pd.DataFrame(available_models), use_container_width=True, hide_index=True)
    else:
        st.write("No trained model files found.")

st.caption("This dashboard summarizes saved application activity and offline evaluation metrics. Risk bands and model scores are educational, not clinical diagnoses.")
