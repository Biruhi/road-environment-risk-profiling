from pathlib import Path

import joblib
import pandas as pd


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

INPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_clean.csv"
)

PERFORMANCE_FILE = (
    RESULTS_DIR
    / "model_performance.csv"
)

PROFILE_OUTPUT_FILE = (
    RESULTS_DIR
    / "road_environment_risk_profiles.csv"
)

TOP_PROFILE_FILE = (
    RESULTS_DIR
    / "top_road_environment_risk_profiles.csv"
)


# =========================================================
# SETTINGS
# =========================================================

MIN_PROFILE_SIZE = 30

TOP_N_PROFILES = 20


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 70)
print("ROAD-ENVIRONMENT RISK PROFILING")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE
)

performance = pd.read_csv(
    PERFORMANCE_FILE
)

print(
    f"\nRows loaded: {len(df):,}"
)


# =========================================================
# IDENTIFY BEST TREE-BASED MODEL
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

best_tree_model = (
    tree_performance
    .iloc[0]["model"]
)


if best_tree_model == "Random Forest":

    MODEL_FILE = (
        MODELS_DIR
        / "random_forest.joblib"
    )

elif best_tree_model == "XGBoost":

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
    f"{best_tree_model}"
)


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load(
    MODEL_FILE
)


# =========================================================
# MODEL FEATURES
# =========================================================

model_features = [
    "speed_limit_model",
    "number_of_vehicles",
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


X = df[
    model_features
].copy()


# =========================================================
# PREDICT SEVERE-CRASH PROBABILITY
# =========================================================

df[
    "predicted_severe_crash_probability"
] = (
    model.predict_proba(
        X
    )[:, 1]
)


df[
    "predicted_severe_crash_risk_percent"
] = (
    df[
        "predicted_severe_crash_probability"
    ]
    * 100
)


# =========================================================
# DEFINE PROFILE VARIABLES
# =========================================================
#
# Keep the profile interpretable.
# We do not combine all variables because that would create
# too many sparse combinations.
#
# These five variables capture the main road-environment
# profile:
#
# - Speed limit
# - Road type
# - Light conditions
# - Road surface
# - Urban/rural context
# =========================================================

profile_columns = [
    "speed_limit_label",
    "road_type_label",
    "light_conditions_label",
    "road_surface_conditions_label",
    "urban_or_rural_area_label",
]


# =========================================================
# BUILD RISK PROFILES
# =========================================================

profiles = (
    df
    .groupby(
        profile_columns,
        dropna=False
    )
    .agg(
        collision_count=(
            "severe_crash",
            "size"
        ),

        observed_severe_crashes=(
            "severe_crash",
            "sum"
        ),

        observed_severe_crash_rate=(
            "severe_crash",
            "mean"
        ),

        mean_predicted_risk=(
            "predicted_severe_crash_probability",
            "mean"
        ),

        median_predicted_risk=(
            "predicted_severe_crash_probability",
            "median"
        ),
    )
    .reset_index()
)


# =========================================================
# CONVERT TO PERCENT
# =========================================================

profiles[
    "observed_severe_crash_rate_percent"
] = (
    profiles[
        "observed_severe_crash_rate"
    ]
    * 100
)


profiles[
    "mean_predicted_risk_percent"
] = (
    profiles[
        "mean_predicted_risk"
    ]
    * 100
)


profiles[
    "median_predicted_risk_percent"
] = (
    profiles[
        "median_predicted_risk"
    ]
    * 100
)


# =========================================================
# REMOVE VERY SMALL PROFILES
# =========================================================
#
# A profile with only a few collisions can have an unstable
# observed severity rate.
#
# We require at least MIN_PROFILE_SIZE observations.
# =========================================================

profiles = profiles[
    profiles[
        "collision_count"
    ] >= MIN_PROFILE_SIZE
].copy()


# =========================================================
# CREATE PROFILE DESCRIPTION
# =========================================================

profiles[
    "risk_profile"
] = (
    "Speed limit: "
    + profiles[
        "speed_limit_label"
    ].astype(str)

    + " | Road type: "
    + profiles[
        "road_type_label"
    ].astype(str)

    + " | Light: "
    + profiles[
        "light_conditions_label"
    ].astype(str)

    + " | Surface: "
    + profiles[
        "road_surface_conditions_label"
    ].astype(str)

    + " | Area: "
    + profiles[
        "urban_or_rural_area_label"
    ].astype(str)
)


# =========================================================
# RANK PROFILES
# =========================================================
#
# Primary ranking:
# model-predicted severe-crash risk
#
# Secondary:
# observed severe-crash rate
# =========================================================

profiles = (
    profiles
    .sort_values(
        [
            "mean_predicted_risk_percent",
            "observed_severe_crash_rate_percent",
        ],
        ascending=[
            False,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)


profiles[
    "risk_rank"
] = (
    range(
        1,
        len(profiles) + 1
    )
)


# =========================================================
# CREATE RISK CATEGORIES
# =========================================================
#
# Risk groups are relative to the profile distribution,
# not universal crash-risk thresholds.
# =========================================================

if len(profiles) >= 4:

    profiles[
        "relative_risk_category"
    ] = pd.qcut(
        profiles[
            "mean_predicted_risk_percent"
        ],
        q=4,
        labels=[
            "Lower",
            "Moderate",
            "High",
            "Highest",
        ],
        duplicates="drop",
    )

else:

    profiles[
        "relative_risk_category"
    ] = "Not classified"


# =========================================================
# FINAL COLUMN ORDER
# =========================================================

final_columns = [
    "risk_rank",
    "risk_profile",
    "relative_risk_category",

    "speed_limit_label",
    "road_type_label",
    "light_conditions_label",
    "road_surface_conditions_label",
    "urban_or_rural_area_label",

    "collision_count",
    "observed_severe_crashes",
    "observed_severe_crash_rate_percent",
    "mean_predicted_risk_percent",
    "median_predicted_risk_percent",
]


profiles = profiles[
    final_columns
].copy()


# =========================================================
# ROUND NUMERIC OUTPUTS
# =========================================================

percentage_columns = [
    "observed_severe_crash_rate_percent",
    "mean_predicted_risk_percent",
    "median_predicted_risk_percent",
]


profiles[
    percentage_columns
] = (
    profiles[
        percentage_columns
    ]
    .round(2)
)


# =========================================================
# SAVE ALL PROFILES
# =========================================================

profiles.to_csv(
    PROFILE_OUTPUT_FILE,
    index=False
)


# =========================================================
# SAVE TOP PROFILES
# =========================================================

top_profiles = (
    profiles
    .head(
        TOP_N_PROFILES
    )
    .copy()
)


top_profiles.to_csv(
    TOP_PROFILE_FILE,
    index=False
)


# =========================================================
# PRINT TOP PROFILES
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    f"TOP {TOP_N_PROFILES} ROAD-ENVIRONMENT RISK PROFILES"
)

print(
    "=" * 70
)


for _, row in top_profiles.iterrows():

    print(
        f"\nRank {int(row['risk_rank'])}"
    )

    print(
        row[
            "risk_profile"
        ]
    )

    print(
        f"Collisions: "
        f"{int(row['collision_count'])}"
    )

    print(
        f"Observed Serious/Fatal rate: "
        f"{row['observed_severe_crash_rate_percent']:.2f}%"
    )

    print(
        f"Mean predicted risk: "
        f"{row['mean_predicted_risk_percent']:.2f}%"
    )


# =========================================================
# SUMMARY
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "RISK PROFILING COMPLETED"
)

print(
    "=" * 70
)


print(
    f"\nModel used: "
    f"{best_tree_model}"
)

print(
    f"\nMinimum profile size: "
    f"{MIN_PROFILE_SIZE} collisions"
)

print(
    f"\nNumber of retained profiles: "
    f"{len(profiles):,}"
)

print(
    f"\nAll profiles saved to:\n"
    f"{PROFILE_OUTPUT_FILE}"
)

print(
    f"\nTop profiles saved to:\n"
    f"{TOP_PROFILE_FILE}"
)