import streamlit as st

from src.database.service import save_prediction
from src.models.model_registry import load_model, is_model_available, ModelNotAvailableError
from src.models.predict import run_prediction
from src.preprocessing.feature_engineering import get_model_registry, check_feature_availability, build_feature_vector
from src.utils.config import get_disclaimer

st.set_page_config(page_title="Risk Screening", page_icon="🔬", layout="wide")
st.title("🔬 Risk Screening")
st.warning(get_disclaimer())

cleaned = st.session_state.get("cleaned_parameters", [])
manual = st.session_state.get("manual_fields", {})

# Build the collected-parameter map: report values win unless they're
# flagged Unparsed; manual fields fill in the rest. Nothing is invented.
collected: dict[str, float] = {}
for c in cleaned:
    if c.get("value") is not None:
        collected[c["name"]] = c["value"]
for key, value in manual.items():
    if value is not None and key not in collected:
        collected[key] = value

if not collected:
    st.info("No parameters available yet. Visit **Upload Report** and **Extracted Parameters** first.")
else:
    st.caption(f"{len(collected)} parameter(s) available for screening.")

    if st.button("Analyze Report", type="primary"):
        results = {}
        for model_def in get_model_registry():
            model_name = model_def["name"]
            check = check_feature_availability(model_name, collected)

            if not check.is_ready:
                results[model_name] = {
                    "status": "insufficient_data",
                    "missing": check.missing_features,
                }
                continue

            if not is_model_available(model_name):
                results[model_name] = {"status": "model_not_trained"}
                continue

            try:
                model = load_model(model_name)
                feature_vector = build_feature_vector(model_name, collected)
                feature_map = dict(zip(model.features, feature_vector))
                prediction = run_prediction(model, feature_map)

                results[model_name] = {
                    "status": "ok",
                    "prediction_label": prediction.prediction_label,
                    "probability": prediction.probability,
                    "risk_category": prediction.risk_category,
                    "algorithm": prediction.algorithm,
                    "version": prediction.model_version,
                }

                report_id = st.session_state.get("current_report_id")
                if report_id:
                    save_prediction(
                        report_id, model_name, prediction.model_version,
                        prediction.prediction_label, prediction.probability,
                    )
            except ModelNotAvailableError:
                results[model_name] = {"status": "model_not_trained"}
            except Exception as exc:
                results[model_name] = {"status": "error", "message": str(exc)}

        st.session_state["screening_results"] = results

    results = st.session_state.get("screening_results", {})
    if results:
        st.markdown("### Risk Screening Results")
        cols = st.columns(len(results))
        for col, (model_name, r) in zip(cols, results.items()):
            with col:
                pretty_name = model_name.replace("_", " ").title()
                st.markdown(f"**{pretty_name}**")
                if r["status"] == "ok":
                    color = {"Low": "green", "Moderate": "orange", "Elevated": "red"}.get(r["risk_category"], "gray")
                    st.markdown(f":{color}[{r['prediction_label']}]")
                    if r["probability"] is not None:
                        st.caption(f"Model-estimated probability for the positive class: {r['probability']*100:.0f}%")
                    st.caption(f"{r['algorithm']} v{r['version']}")
                elif r["status"] == "insufficient_data":
                    st.markdown(":gray[Insufficient Data]")
                    st.caption("Missing: " + ", ".join(r["missing"]))
                elif r["status"] == "model_not_trained":
                    st.markdown(":gray[Model not yet trained]")
                    st.caption("See Model Information page.")
                else:
                    st.markdown(":red[Error]")
                    st.caption(r.get("message", "Prediction failed."))

        st.markdown("---")
        st.caption(
            "Risk categories are project-defined buckets around a model's estimated "
            "probability (see config.yaml risk_thresholds) — not clinical diagnostic thresholds."
        )
        st.info("Visit **Model Explanation** to see which factors influenced a specific model's output.")
