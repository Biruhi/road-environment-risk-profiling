from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

PROFILE_FILE = (
    RESULTS_DIR
    / "road_environment_risk_profiles.csv"
)

TOP_PROFILE_FILE = (
    RESULTS_DIR
    / "top_road_environment_risk_profiles.csv"
)

SHAP_VARIABLE_FILE = (
    RESULTS_DIR
    / "shap_variable_importance.csv"
)

MODEL_PERFORMANCE_FILE = (
    RESULTS_DIR
    / "model_performance.csv"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 70)
print("FINAL FIGURE GENERATION")
print("=" * 70)

profiles = pd.read_csv(
    PROFILE_FILE
)

top_profiles = pd.read_csv(
    TOP_PROFILE_FILE
)

shap_variables = pd.read_csv(
    SHAP_VARIABLE_FILE
)

model_performance = pd.read_csv(
    MODEL_PERFORMANCE_FILE
)


# =========================================================
# 24. TOP RISK PROFILES
# =========================================================

plot_df = (
    top_profiles
    .head(10)
    .copy()
)

plot_df = plot_df.sort_values(
    "mean_predicted_risk_percent",
    ascending=True
)

plt.figure(
    figsize=(11, 8)
)

plt.barh(
    plot_df["risk_profile"],
    plot_df["mean_predicted_risk_percent"]
)

plt.xlabel(
    "Mean Predicted Serious/Fatal Crash Risk (%)"
)

plt.ylabel(
    "Road-Environment Risk Profile"
)

plt.title(
    "Top Road-Environment Risk Profiles"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "24_top_risk_profiles.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 25. OBSERVED VS PREDICTED RISK
# =========================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    profiles[
        "observed_severe_crash_rate_percent"
    ],
    profiles[
        "mean_predicted_risk_percent"
    ],
)

maximum_value = max(
    profiles[
        "observed_severe_crash_rate_percent"
    ].max(),

    profiles[
        "mean_predicted_risk_percent"
    ].max(),
)

plt.plot(
    [0, maximum_value],
    [0, maximum_value],
    linestyle="--"
)

plt.xlabel(
    "Observed Serious/Fatal Crash Rate (%)"
)

plt.ylabel(
    "Mean Predicted Serious/Fatal Risk (%)"
)

plt.title(
    "Observed vs Predicted Risk Across Road-Environment Profiles"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "25_observed_vs_predicted_risk.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 26. RISK BY SPEED LIMIT
# =========================================================

speed_risk = (
    profiles
    .groupby(
        "speed_limit_label"
    )
    .agg(
        mean_predicted_risk_percent=(
            "mean_predicted_risk_percent",
            "mean"
        ),

        profile_count=(
            "risk_profile",
            "size"
        ),
    )
    .reset_index()
)


speed_order = [
    "20 mph",
    "30 mph",
    "40 mph",
    "50 mph",
    "60 mph",
    "70 mph",
]


speed_risk[
    "speed_limit_label"
] = pd.Categorical(
    speed_risk[
        "speed_limit_label"
    ],
    categories=speed_order,
    ordered=True,
)


speed_risk = (
    speed_risk
    .sort_values(
        "speed_limit_label"
    )
)


plt.figure(
    figsize=(8, 5)
)

plt.bar(
    speed_risk[
        "speed_limit_label"
    ].astype(str),

    speed_risk[
        "mean_predicted_risk_percent"
    ],
)

plt.xlabel(
    "Speed Limit"
)

plt.ylabel(
    "Mean Predicted Serious/Fatal Risk (%)"
)

plt.title(
    "Predicted Risk by Speed Limit"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "26_predicted_risk_by_speed_limit.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 27. RISK BY URBAN/RURAL AREA
# =========================================================

area_risk = (
    profiles
    .groupby(
        "urban_or_rural_area_label"
    )
    .agg(
        mean_predicted_risk_percent=(
            "mean_predicted_risk_percent",
            "mean"
        ),

        profile_count=(
            "risk_profile",
            "size"
        ),
    )
    .reset_index()
)


plt.figure(
    figsize=(7, 5)
)

plt.bar(
    area_risk[
        "urban_or_rural_area_label"
    ],

    area_risk[
        "mean_predicted_risk_percent"
    ],
)

plt.xlabel(
    "Area Type"
)

plt.ylabel(
    "Mean Predicted Serious/Fatal Risk (%)"
)

plt.title(
    "Predicted Risk by Urban/Rural Area"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "27_predicted_risk_by_urban_rural.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 28. RISK BY LIGHT CONDITIONS
# =========================================================

light_risk = (
    profiles
    .groupby(
        "light_conditions_label"
    )
    .agg(
        mean_predicted_risk_percent=(
            "mean_predicted_risk_percent",
            "mean"
        ),

        profile_count=(
            "risk_profile",
            "size"
        ),
    )
    .reset_index()
)


light_risk = (
    light_risk
    .sort_values(
        "mean_predicted_risk_percent",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    light_risk[
        "light_conditions_label"
    ],

    light_risk[
        "mean_predicted_risk_percent"
    ],
)

plt.xlabel(
    "Mean Predicted Serious/Fatal Risk (%)"
)

plt.ylabel(
    "Light Conditions"
)

plt.title(
    "Predicted Risk by Light Conditions"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "28_predicted_risk_by_light_conditions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 29. RISK BY ROAD SURFACE
# =========================================================

surface_risk = (
    profiles
    .groupby(
        "road_surface_conditions_label"
    )
    .agg(
        mean_predicted_risk_percent=(
            "mean_predicted_risk_percent",
            "mean"
        ),

        profile_count=(
            "risk_profile",
            "size"
        ),
    )
    .reset_index()
)


surface_risk = (
    surface_risk
    .sort_values(
        "mean_predicted_risk_percent",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    surface_risk[
        "road_surface_conditions_label"
    ],

    surface_risk[
        "mean_predicted_risk_percent"
    ],
)

plt.xlabel(
    "Mean Predicted Serious/Fatal Risk (%)"
)

plt.ylabel(
    "Road Surface Conditions"
)

plt.title(
    "Predicted Risk by Road Surface Conditions"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "29_predicted_risk_by_road_surface.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 30. RISK BY ROAD TYPE
# =========================================================

road_type_risk = (
    profiles
    .groupby(
        "road_type_label"
    )
    .agg(
        mean_predicted_risk_percent=(
            "mean_predicted_risk_percent",
            "mean"
        ),

        profile_count=(
            "risk_profile",
            "size"
        ),
    )
    .reset_index()
)


road_type_risk = (
    road_type_risk
    .sort_values(
        "mean_predicted_risk_percent",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    road_type_risk[
        "road_type_label"
    ],

    road_type_risk[
        "mean_predicted_risk_percent"
    ],
)

plt.xlabel(
    "Mean Predicted Serious/Fatal Risk (%)"
)

plt.ylabel(
    "Road Type"
)

plt.title(
    "Predicted Risk by Road Type"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "30_predicted_risk_by_road_type.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 31. SHAP VARIABLE IMPORTANCE
# =========================================================

shap_plot = (
    shap_variables
    .sort_values(
        "mean_absolute_shap",
        ascending=True
    )
)


plt.figure(
    figsize=(9, 7)
)

plt.barh(
    shap_plot[
        "variable"
    ],

    shap_plot[
        "mean_absolute_shap"
    ],
)

plt.xlabel(
    "Mean Aggregated |SHAP Value|"
)

plt.ylabel(
    "Road / Environment Variable"
)

plt.title(
    "Explainable ML Variable Importance"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "31_explainable_ml_variable_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 32. FINAL MODEL PERFORMANCE
# =========================================================

model_plot = (
    model_performance[
        [
            "model",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]
    ]
    .set_index(
        "model"
    )
)


plt.figure(
    figsize=(10, 6)
)

model_plot.plot(
    kind="bar",
    ax=plt.gca()
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Score"
)

plt.title(
    "Final Machine Learning Model Performance"
)

plt.ylim(
    0,
    1
)

plt.xticks(
    rotation=0
)

plt.legend(
    title="Metric"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "32_final_model_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# SAVE AGGREGATED RISK TABLES
# =========================================================

speed_risk.to_csv(
    RESULTS_DIR
    / "risk_by_speed_limit.csv",
    index=False
)

area_risk.to_csv(
    RESULTS_DIR
    / "risk_by_urban_rural.csv",
    index=False
)

light_risk.to_csv(
    RESULTS_DIR
    / "risk_by_light_conditions.csv",
    index=False
)

surface_risk.to_csv(
    RESULTS_DIR
    / "risk_by_road_surface.csv",
    index=False
)

road_type_risk.to_csv(
    RESULTS_DIR
    / "risk_by_road_type.csv",
    index=False
)


# =========================================================
# FINISHED
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "FINAL FIGURE GENERATION COMPLETED"
)

print(
    "=" * 70
)

print(
    f"\nFigures saved to:\n"
    f"{FIGURES_DIR}"
)

print(
    f"\nAggregated risk tables saved to:\n"
    f"{RESULTS_DIR}"
)