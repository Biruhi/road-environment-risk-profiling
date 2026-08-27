from pathlib import Path

import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Road Environment Risk Profiling",
    page_icon="🚧",
    layout="wide",
)


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


# =========================================================
# HELPERS
# =========================================================

@st.cache_data
def load_csv(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        return None

    return pd.read_csv(path)


def show_image(
    filename,
    caption=None,
):

    path = FIGURES_DIR / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            width="stretch",
        )


# =========================================================
# LOAD RESULTS
# =========================================================

performance = load_csv(
    "model_performance.csv"
)

best_model = load_csv(
    "best_model_summary.csv"
)

shap_importance = load_csv(
    "shap_variable_importance.csv"
)

risk_profiles = load_csv(
    "road_environment_risk_profiles.csv"
)

top_profiles = load_csv(
    "top_road_environment_risk_profiles.csv"
)

risk_speed = load_csv(
    "risk_by_speed_limit.csv"
)

risk_area = load_csv(
    "risk_by_urban_rural.csv"
)

risk_light = load_csv(
    "risk_by_light_conditions.csv"
)

risk_surface = load_csv(
    "risk_by_road_surface.csv"
)

risk_road_type = load_csv(
    "risk_by_road_type.csv"
)


# =========================================================
# TITLE
# =========================================================

st.title(
    "🚧 Explainable Machine Learning for Road Environment Risk Profiling"
)

st.subheader(
    "UK STATS19 Road Collision Data"
)

st.markdown(
    """
This project identifies road and environmental conditions associated with
**serious or fatal road collisions** using machine learning and explainable AI.

The workflow combines:

- Logistic Regression
- Optuna-tuned Random Forest
- Optuna-tuned XGBoost
- SHAP explainability
- Road-environment risk profiling
"""
)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title(
    "Navigation"
)

page = st.sidebar.radio(
    "Select section",
    [
        "Project Overview",
        "Exploratory Analysis",
        "Model Performance",
        "Explainable ML",
        "Risk Profiles",
        "Key Findings",
    ],
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "### Dataset"
)

st.sidebar.write(
    "Working sample: **10,000 collisions**"
)

st.sidebar.write(
    "Source: **UK STATS19**"
)

st.sidebar.write(
    "Outcome: **Serious/Fatal vs Slight**"
)

st.sidebar.write(
    "Tuning: **Optuna**"
)


# =========================================================
# PROJECT OVERVIEW
# =========================================================

if page == "Project Overview":

    st.header(
        "Project Overview"
    )

    st.markdown(
        """
### Objective

The objective is to identify and explain road-environment combinations associated
with higher predicted probability of serious or fatal collisions.

### Target

The original STATS19 collision-severity field is converted to:

- **0 = Slight**
- **1 = Serious/Fatal**

### Predictors

The analysis uses variables such as:

- Speed limit
- Number of vehicles
- Road class
- Road type
- Junction detail
- Junction control
- Pedestrian crossing
- Light conditions
- Weather conditions
- Road surface conditions
- Special conditions at site
- Carriageway hazards
- Urban/rural area

### Workflow
"""
    )

    st.code(
        """
STATS19 Collision Data
        ↓
Stratified 10,000-Row Sample
        ↓
Data Cleaning
        ↓
Official DfT Labels
        ↓
Exploratory Analysis
        ↓
Logistic Regression
        ↓
Optuna Random Forest
        ↓
Optuna XGBoost
        ↓
Final Model Evaluation
        ↓
SHAP Explainability
        ↓
Road-Environment Risk Profiles
        ↓
Safety Interpretation
        """,
        language=None,
    )


# =========================================================
# EXPLORATORY ANALYSIS
# =========================================================

elif page == "Exploratory Analysis":

    st.header(
        "Exploratory Road-Environment Analysis"
    )

    st.markdown(
        """
All figures use readable **DfT STATS19 category labels** rather than unexplained
numeric codes.
"""
    )

    col1, col2 = st.columns(2)

    with col1:

        show_image(
            "01_crash_severity_distribution.png",
            "Crash severity distribution",
        )

        show_image(
            "03_severity_by_road_type.png",
            "Serious/Fatal crash rate by road type",
        )

        show_image(
            "05_severity_by_weather_conditions.png",
            "Serious/Fatal crash rate by weather conditions",
        )

        show_image(
            "07_severity_by_urban_rural.png",
            "Serious/Fatal crash rate by urban/rural area",
        )

        show_image(
            "09_severity_by_junction_detail.png",
            "Serious/Fatal crash rate by junction detail",
        )

    with col2:

        show_image(
            "02_severity_by_speed_limit.png",
            "Serious/Fatal crash rate by speed limit",
        )

        show_image(
            "04_severity_by_light_conditions.png",
            "Serious/Fatal crash rate by light conditions",
        )

        show_image(
            "06_severity_by_road_surface.png",
            "Serious/Fatal crash rate by road surface",
        )

        show_image(
            "08_severity_by_road_class.png",
            "Serious/Fatal crash rate by road class",
        )

        show_image(
            "10_severity_by_number_of_vehicles.png",
            "Serious/Fatal crash rate by number of vehicles",
        )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.header(
        "Machine Learning Model Performance"
    )

    if performance is None:

        st.error(
            "model_performance.csv was not found."
        )

    else:

        st.dataframe(
            performance.round(4),
            width="stretch",
            hide_index=True,
        )

    if best_model is not None:

        row = best_model.iloc[0]

        st.subheader(
            "Best Model"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Model",
            row["best_model"],
        )

        c2.metric(
            "F1-score",
            f"{row['f1_score']:.3f}",
        )

        c3.metric(
            "Recall",
            f"{row['recall']:.3f}",
        )

        c4.metric(
            "ROC-AUC",
            f"{row['roc_auc']:.3f}",
        )

    st.markdown(
        """
### Model-selection approach

Logistic Regression is used as a baseline.

Random Forest and XGBoost are tuned with **Optuna using validation F1-score**.

The final test set remains untouched during hyperparameter optimization.
"""
    )

    show_image(
        "11_model_performance_comparison.png",
        "Model performance comparison",
    )

    col1, col2 = st.columns(2)

    with col1:

        show_image(
            "12_f1_score_comparison.png",
            "F1-score comparison",
        )

        show_image(
            "14_roc_auc_comparison.png",
            "ROC-AUC comparison",
        )

        show_image(
            "16_confusion_matrix_random_forest.png",
            "Random Forest confusion matrix",
        )

        show_image(
            "19_optuna_random_forest_history.png",
            "Random Forest Optuna optimization",
        )

    with col2:

        show_image(
            "13_recall_comparison.png",
            "Recall comparison",
        )

        show_image(
            "18_roc_curves.png",
            "ROC curves",
        )

        show_image(
            "17_confusion_matrix_xgboost.png",
            "XGBoost confusion matrix",
        )

        show_image(
            "20_optuna_xgboost_history.png",
            "XGBoost Optuna optimization",
        )


# =========================================================
# EXPLAINABLE ML
# =========================================================

elif page == "Explainable ML":

    st.header(
        "SHAP Explainability"
    )

    st.markdown(
        """
SHAP is used to explain the best-performing tree-based model.

The analysis answers:

- Which road and environmental factors matter most?
- Which specific conditions increase or decrease predicted severe-crash risk?
- How important is each original road-environment variable after combining
  one-hot encoded categories?
"""
    )

    if shap_importance is not None:

        st.subheader(
            "Variable Importance"
        )

        st.dataframe(
            shap_importance.round(4),
            width="stretch",
            hide_index=True,
        )

    show_image(
        "21_shap_global_feature_importance.png",
        "SHAP feature importance",
    )

    show_image(
        "22_shap_summary_plot.png",
        "SHAP summary plot",
    )

    show_image(
        "23_shap_variable_importance.png",
        "Aggregated SHAP importance by road-environment variable",
    )


# =========================================================
# RISK PROFILES
# =========================================================

elif page == "Risk Profiles":

    st.header(
        "Road-Environment Risk Profiles"
    )

    st.markdown(
        """
A risk profile combines:

- Speed limit
- Road type
- Light conditions
- Road surface conditions
- Urban/rural context

Only profiles with a sufficient number of collisions are retained to reduce
instability from very small groups.
"""
    )

    if top_profiles is not None:

        st.subheader(
            "Highest-Ranked Profiles"
        )

        display_columns = [
            "risk_rank",
            "risk_profile",
            "collision_count",
            "observed_severe_crash_rate_percent",
            "mean_predicted_risk_percent",
        ]

        available_columns = [
            col
            for col in display_columns
            if col in top_profiles.columns
        ]

        st.dataframe(
            top_profiles[
                available_columns
            ].head(20),
            width="stretch",
            hide_index=True,
        )

    show_image(
        "24_top_risk_profiles.png",
        "Highest-ranked road-environment risk profiles",
    )

    show_image(
        "25_observed_vs_predicted_risk.png",
        "Observed versus model-predicted risk",
    )

    st.subheader(
        "Risk by Road and Environmental Context"
    )

    col1, col2 = st.columns(2)

    with col1:

        show_image(
            "26_predicted_risk_by_speed_limit.png",
            "Predicted risk by speed limit",
        )

        show_image(
            "28_predicted_risk_by_light_conditions.png",
            "Predicted risk by light conditions",
        )

        show_image(
            "30_predicted_risk_by_road_type.png",
            "Predicted risk by road type",
        )

    with col2:

        show_image(
            "27_predicted_risk_by_urban_rural.png",
            "Predicted risk by urban/rural area",
        )

        show_image(
            "29_predicted_risk_by_road_surface.png",
            "Predicted risk by road surface",
        )


# =========================================================
# KEY FINDINGS
# =========================================================

elif page == "Key Findings":

    st.header(
        "Key Findings"
    )

    if performance is not None:

        ranking = (
            performance
            .sort_values(
                "f1_score",
                ascending=False,
            )
            .reset_index(
                drop=True
            )
        )

        best = ranking.iloc[0]

        st.markdown(
            f"""
### Best predictive model

The highest test F1-score was achieved by **{best['model']}**.

- F1-score: **{best['f1_score']:.3f}**
- Recall: **{best['recall']:.3f}**
- Precision: **{best['precision']:.3f}**
- ROC-AUC: **{best['roc_auc']:.3f}**
"""
        )

    if shap_importance is not None and not shap_importance.empty:

        st.subheader(
            "Most Important Road-Environment Factors"
        )

        top_variables = (
            shap_importance
            .head(5)
        )

        for _, row in top_variables.iterrows():

            st.write(
                f"• **{row['variable']}**"
            )

    if top_profiles is not None and not top_profiles.empty:

        top = top_profiles.iloc[0]

        st.subheader(
            "Highest-Ranked Risk Profile"
        )

        st.write(
            top["risk_profile"]
        )

        st.write(
            f"Mean predicted serious/fatal risk: "
            f"**{top['mean_predicted_risk_percent']:.2f}%**"
        )

        st.write(
            f"Observed serious/fatal crash rate: "
            f"**{top['observed_severe_crash_rate_percent']:.2f}%**"
        )

        st.write(
            f"Collisions represented: "
            f"**{int(top['collision_count'])}**"
        )

    st.markdown(
        """
### Interpretation

The purpose of the model is not simply to classify collision severity.

The main contribution is to convert machine-learning predictions into
**interpretable road-environment risk profiles** that can support road-safety
prioritization.

The project therefore combines prediction, explainability, and practical
transportation-safety interpretation.
"""
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Explainable machine learning for road-environment risk profiling "
    "using UK STATS19 collision data."
)