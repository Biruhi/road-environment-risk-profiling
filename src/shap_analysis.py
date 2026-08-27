from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"

INPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_clean.csv"
)

PERFORMANCE_FILE = (
    RESULTS_DIR
    / "model_performance.csv"
)

SHAP_IMPORTANCE_FILE = (
    RESULTS_DIR
    / "shap_feature_importance.csv"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 70)
print("SHAP EXPLAINABILITY ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE
)

performance = pd.read_csv(
    PERFORMANCE_FILE
)


# =========================================================
# FEATURE DEFINITIONS
# =========================================================

numeric_features = [
    "speed_limit_model",
    "number_of_vehicles",
]

categorical_features = [
    "first_road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "pedestrian_crossing",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "special_conditions_at_site",
    "carriageway_hazards",
    "urban_or_rural_area",
]

features = (
    numeric_features
    + categorical_features
)

X = df[
    features
].copy()


# =========================================================
# FIND BEST TREE MODEL
# =========================================================
#
# Logistic Regression is not used for TreeExplainer.
# We choose the better of:
# - Random Forest
# - XGBoost
# based on final F1-score.
# =========================================================

tree_performance = performance[
    performance["model"].isin(
        [
            "Random Forest",
            "XGBoost",
        ]
    )
].copy()

tree_performance = tree_performance.sort_values(
    "f1_score",
    ascending=False
)

best_tree_model_name = (
    tree_performance
    .iloc[0]["model"]
)


if best_tree_model_name == "Random Forest":

    MODEL_FILE = (
        MODELS_DIR
        / "random_forest.joblib"
    )

elif best_tree_model_name == "XGBoost":

    MODEL_FILE = (
        MODELS_DIR
        / "xgboost.joblib"
    )

else:

    raise RuntimeError(
        "No supported tree-based model found."
    )


print(
    f"\nBest tree model: "
    f"{best_tree_model_name}"
)

print(
    f"Loading model:\n{MODEL_FILE}"
)


# =========================================================
# LOAD PIPELINE
# =========================================================

pipeline = joblib.load(
    MODEL_FILE
)

preprocessor = pipeline.named_steps[
    "preprocessor"
]

classifier = pipeline.named_steps[
    "classifier"
]


# =========================================================
# TRANSFORM FEATURES
# =========================================================

X_transformed = preprocessor.transform(
    X
)


# =========================================================
# GET ENCODED FEATURE NAMES
# =========================================================

feature_names = (
    preprocessor
    .get_feature_names_out()
    .tolist()
)


# =========================================================
# CLEAN FEATURE NAMES
# =========================================================
#
# Example raw names:
#
# numeric__speed_limit_model
# categorical__road_type_6
#
# We convert these into readable labels.
# =========================================================

from stats19_labels import (
    STATS19_LABELS,
    VARIABLE_DISPLAY_NAMES,
)


def clean_feature_name(
    encoded_name
):

    # -----------------------------------------------------
    # Numeric features
    # -----------------------------------------------------

    if encoded_name.startswith(
        "numeric__"
    ):

        variable = encoded_name.replace(
            "numeric__",
            ""
        )

        if variable == "speed_limit_model":
            return "Speed limit"

        return VARIABLE_DISPLAY_NAMES.get(
            variable,
            variable
        )


    # -----------------------------------------------------
    # Categorical features
    # -----------------------------------------------------

    if encoded_name.startswith(
        "categorical__"
    ):

        encoded_name = encoded_name.replace(
            "categorical__",
            ""
        )

        # Find which original variable this belongs to.

        possible_variables = sorted(
            STATS19_LABELS.keys(),
            key=len,
            reverse=True
        )

        for variable in possible_variables:

            prefix = (
                variable
                + "_"
            )

            if encoded_name.startswith(
                prefix
            ):

                code_text = encoded_name[
                    len(prefix):
                ]

                try:

                    code = int(
                        float(
                            code_text
                        )
                    )

                except ValueError:

                    code = code_text


                official_label = (
                    STATS19_LABELS[
                        variable
                    ].get(
                        code,
                        str(code)
                    )
                )


                variable_name = (
                    VARIABLE_DISPLAY_NAMES
                    .get(
                        variable,
                        variable
                    )
                )


                return (
                    f"{variable_name}: "
                    f"{official_label}"
                )

        return encoded_name


    return encoded_name


clean_feature_names = [
    clean_feature_name(
        name
    )
    for name in feature_names
]


# =========================================================
# SAMPLE FOR SHAP
# =========================================================
#
# Using all rows is unnecessary for a portfolio project.
# This keeps computation manageable.
# =========================================================

SHAP_SAMPLE_SIZE = min(
    2000,
    len(df)
)

rng = np.random.RandomState(
    42
)

sample_indices = rng.choice(
    len(df),
    size=SHAP_SAMPLE_SIZE,
    replace=False
)


if hasattr(
    X_transformed,
    "toarray"
):

    X_shap = X_transformed[
        sample_indices
    ].toarray()

else:

    X_shap = X_transformed[
        sample_indices
    ]


print(
    f"\nSHAP sample size: "
    f"{SHAP_SAMPLE_SIZE:,}"
)


# =========================================================
# CREATE SHAP EXPLAINER
# =========================================================

explainer = shap.TreeExplainer(
    classifier
)

shap_values = explainer.shap_values(
    X_shap
)


# =========================================================
# HANDLE SHAP OUTPUT FORMAT
# =========================================================
#
# Random Forest can return:
#
# [class_0_values, class_1_values]
#
# XGBoost generally returns:
#
# array
# =========================================================

if isinstance(
    shap_values,
    list
):

    if len(shap_values) == 2:

        shap_values_positive = (
            shap_values[1]
        )

    else:

        shap_values_positive = (
            shap_values[0]
        )

else:

    shap_values_positive = (
        shap_values
    )


# =========================================================
# GLOBAL SHAP IMPORTANCE
# =========================================================

mean_abs_shap = np.abs(
    shap_values_positive
).mean(
    axis=0
)


importance_df = pd.DataFrame(
    {
        "feature":
            clean_feature_names,

        "mean_absolute_shap":
            mean_abs_shap,
    }
)


importance_df = (
    importance_df
    .sort_values(
        "mean_absolute_shap",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


importance_df.to_csv(
    SHAP_IMPORTANCE_FILE,
    index=False
)


# =========================================================
# 21. SHAP GLOBAL FEATURE IMPORTANCE
# =========================================================

top_n = min(
    20,
    len(
        importance_df
    )
)


top_importance = (
    importance_df
    .head(
        top_n
    )
    .sort_values(
        "mean_absolute_shap",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 8)
)

plt.barh(
    top_importance[
        "feature"
    ],
    top_importance[
        "mean_absolute_shap"
    ]
)

plt.xlabel(
    "Mean |SHAP Value|"
)

plt.ylabel(
    "Feature"
)

plt.title(
    f"SHAP Global Feature Importance — "
    f"{best_tree_model_name}"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "21_shap_global_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 22. SHAP SUMMARY PLOT
# =========================================================

plt.figure()

shap.summary_plot(
    shap_values_positive,
    X_shap,
    feature_names=clean_feature_names,
    max_display=20,
    show=False,
)

plt.title(
    f"SHAP Summary Plot — "
    f"{best_tree_model_name}"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "22_shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# AGGREGATE SHAP BY ORIGINAL VARIABLE
# =========================================================
#
# One-hot encoding can create many dummy features.
# This section aggregates them back to the original
# road/environment variable.
# =========================================================

variable_groups = {}


for i, encoded_name in enumerate(
    feature_names
):

    if encoded_name.startswith(
        "numeric__"
    ):

        variable = encoded_name.replace(
            "numeric__",
            ""
        )

        if variable == "speed_limit_model":
            variable = "speed_limit"


    elif encoded_name.startswith(
        "categorical__"
    ):

        cleaned = encoded_name.replace(
            "categorical__",
            ""
        )

        variable = None

        possible_variables = sorted(
            categorical_features,
            key=len,
            reverse=True
        )

        for candidate in possible_variables:

            if cleaned.startswith(
                candidate + "_"
            ):

                variable = candidate
                break

        if variable is None:
            variable = cleaned

    else:

        variable = encoded_name


    variable_groups.setdefault(
        variable,
        []
    ).append(
        i
    )


aggregated_rows = []


for variable, indices in (
    variable_groups.items()
):

    variable_shap = (
        np.abs(
            shap_values_positive[
                :,
                indices
            ]
        )
        .sum(
            axis=1
        )
        .mean()
    )


    display_name = (
        VARIABLE_DISPLAY_NAMES
        .get(
            variable,
            variable
        )
    )


    aggregated_rows.append(
        {
            "variable":
                display_name,

            "mean_absolute_shap":
                variable_shap,
        }
    )


aggregated_df = pd.DataFrame(
    aggregated_rows
)


aggregated_df = (
    aggregated_df
    .sort_values(
        "mean_absolute_shap",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


aggregated_df.to_csv(
    RESULTS_DIR
    / "shap_variable_importance.csv",
    index=False
)


# =========================================================
# 23. AGGREGATED VARIABLE IMPORTANCE
# =========================================================

plot_aggregated = (
    aggregated_df
    .sort_values(
        "mean_absolute_shap",
        ascending=True
    )
)


plt.figure(
    figsize=(9, 7)
)

plt.barh(
    plot_aggregated[
        "variable"
    ],
    plot_aggregated[
        "mean_absolute_shap"
    ]
)

plt.xlabel(
    "Mean Aggregated |SHAP Value|"
)

plt.ylabel(
    "Road / Environment Variable"
)

plt.title(
    "Aggregated SHAP Importance by Road-Environment Variable"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "23_shap_variable_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# TOP FEATURES
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "TOP SHAP FEATURES"
)

print(
    "=" * 70
)


print(
    "\n"
    + importance_df
    .head(15)
    .to_string(
        index=False
    )
)


print(
    "\n" + "=" * 70
)

print(
    "TOP ROAD / ENVIRONMENT VARIABLES"
)

print(
    "=" * 70
)


print(
    "\n"
    + aggregated_df
    .head(10)
    .to_string(
        index=False
    )
)


# =========================================================
# FINISHED
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "SHAP ANALYSIS COMPLETED"
)

print(
    "=" * 70
)


print(
    f"\nModel explained: "
    f"{best_tree_model_name}"
)

print(
    f"\nSHAP feature importance saved to:\n"
    f"{SHAP_IMPORTANCE_FILE}"
)

print(
    f"\nAggregated SHAP importance saved to:\n"
    f"{RESULTS_DIR / 'shap_variable_importance.csv'}"
)

print(
    f"\nFigures saved to:\n"
    f"{FIGURES_DIR}"
)