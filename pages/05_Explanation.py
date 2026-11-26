
import plotly.express as px
import streamlit as st

from src.explainability.explainer import explain_prediction
from src.models.model_registry import (
    load_model,
    ModelNotAvailableError,
)
from src.preprocessing.feature_engineering import (
    check_feature_availability,
    build_feature_vector,
)
from src.utils.config import get_disclaimer


st.set_page_config(
    page_title="Model Explanation",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Model Explanation")
st.warning(get_disclaimer())

results = st.session_state.get("screening_results", {})

ok_models = [
    name
    for name, result in results.items()
    if result.get("status") == "ok"
]

if not ok_models:

    st.info(
        "Run Risk Screening first to get an explanation "
        "for a completed prediction."
    )

else:

    selected = st.selectbox(
        "Choose a model result to explain",
        ok_models,
        format_func=lambda name: name.replace(
            "_", " "
        ).title(),
    )

    cleaned = st.session_state.get(
        "cleaned_parameters", []
    )

    manual = st.session_state.get(
        "manual_fields", {}
    )

    collected = {}

    for parameter in cleaned:
        if parameter.get("value") is not None:
            collected[parameter["name"]] = parameter["value"]

    for key, value in manual.items():
        if value is not None and key not in collected:
            collected[key] = value

    try:

        model = load_model(selected)

        check = check_feature_availability(
            selected,
            collected,
        )

        if not check.is_ready:

            st.warning(
                "Underlying data has changed since this prediction "
                "was run. Please rerun Risk Screening."
            )

        else:

            feature_vector = build_feature_vector(
                selected,
                collected,
            )

            feature_map = dict(
                zip(model.features, feature_vector)
            )

            contributions = explain_prediction(
                model,
                feature_map,
            )

            if not contributions:

                st.info(
                    "No feature explanation is available "
                    "for this model."
                )

            else:

                method = contributions[0].method

                sorted_contributions = sorted(
                    contributions,
                    key=lambda item: abs(item.contribution),
                    reverse=True,
                )

                is_shap = method == "SHAP"

                if is_shap:

                    chart_title = (
                        f"Patient-Specific SHAP Explanation — "
                        f"{selected.replace('_', ' ').title()}"
                    )

                    x_label = (
                        "SHAP value (signed impact on model output)"
                    )

                    colors = [
                        "Positive impact"
                        if item.contribution > 0
                        else "Negative impact"
                        for item in sorted_contributions
                    ]

                    fig = px.bar(
                        x=[
                            item.contribution
                            for item in sorted_contributions
                        ],
                        y=[
                            item.feature
                            for item in sorted_contributions
                        ],
                        color=colors,
                        orientation="h",
                        color_discrete_map={
                            "Positive impact": "#D95F59",
                            "Negative impact": "#2878B5",
                        },
                        labels={
                            "x": x_label,
                            "y": "Feature",
                            "color": "Direction",
                        },
                        title=chart_title,
                    )

                    st.caption(
                        "SHAP values show how each feature shifts "
                        "the model output relative to its baseline. "
                        "They describe model behaviour, not medical causation."
                    )

                else:

                    chart_title = (
                        f"Model Feature Importance — "
                        f"{selected.replace('_', ' ').title()}"
                    )

                    x_label = (
                        "Relative feature importance (magnitude)"
                    )

                    fig = px.bar(
                        x=[
                            abs(item.contribution)
                            for item in sorted_contributions
                        ],
                        y=[
                            item.feature
                            for item in sorted_contributions
                        ],
                        orientation="h",
                        labels={
                            "x": x_label,
                            "y": "Feature",
                        },
                        title=chart_title,
                    )

                    st.info(
                        f"Explanation method: {method}. "
                        "This fallback shows overall model feature "
                        "importance or coefficient magnitude. It does "
                        "not indicate whether a feature increases or "
                        "decreases this patient's predicted risk."
                    )

                fig.update_layout(
                    yaxis={"categoryorder": "total ascending"},
                    height=500,
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

                st.caption(
                    "These explanations describe statistical patterns "
                    "learned by the model. They do not establish that "
                    "any feature caused a disease."
                )

    except ModelNotAvailableError:

        st.info("This model has not been trained yet.")

    except Exception as error:

        st.error(
            f"Unable to generate explanation: {error}"
        )
