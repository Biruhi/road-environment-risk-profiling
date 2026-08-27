from pathlib import Path

import numpy as np
import pandas as pd

from stats19_labels import add_official_labels


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

INPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_10000.csv"
)

OUTPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_clean.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "data_cleaning_summary.csv"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 70)
print("STATS19 DATA CLEANING")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE
)

initial_rows = len(df)

print(
    f"\nInput rows: {initial_rows:,}"
)

print(
    f"Input columns: {df.shape[1]}"
)


# =========================================================
# REMOVE EXACT DUPLICATES
# =========================================================

duplicates_before = int(
    df.duplicated().sum()
)

df = (
    df
    .drop_duplicates()
    .copy()
)

print(
    f"\nDuplicate rows removed: "
    f"{duplicates_before:,}"
)


# =========================================================
# VALIDATE COLLISION SEVERITY
# =========================================================
#
# Official STATS19 codes:
#
# 1 = Fatal
# 2 = Serious
# 3 = Slight
#
# Analysis target:
#
# 1 = Serious/Fatal
# 0 = Slight
# =========================================================

rows_before_severity = len(df)

df = df[
    df["collision_severity"].isin(
        [1, 2, 3]
    )
].copy()

rows_removed_invalid_severity = (
    rows_before_severity
    - len(df)
)


df["severe_crash"] = (
    df["collision_severity"]
    .isin([1, 2])
    .astype(int)
)


# =========================================================
# CONVERT VARIABLES TO NUMERIC
# =========================================================

numeric_columns = [
    "collision_year",
    "collision_severity",
    "severe_crash",
    "number_of_vehicles",
    "first_road_class",
    "road_type",
    "speed_limit",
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


for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )


# =========================================================
# REMOVE TRUE MISSING VALUES
# =========================================================

required_columns = [
    "collision_year",
    "collision_severity",
    "number_of_vehicles",
    "first_road_class",
    "road_type",
    "speed_limit",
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


rows_before_nan_removal = len(df)

df = df.dropna(
    subset=required_columns
).copy()

rows_removed_nan = (
    rows_before_nan_removal
    - len(df)
)


# =========================================================
# REMOVE UNKNOWN / MISSING CATEGORICAL CODES
# =========================================================
#
# These codes do not describe meaningful road or
# environmental conditions, so they are removed rather
# than imputed.
#
# IMPORTANT:
# The code values below are variable-specific.
# A code is removed only when it means unknown,
# unallocated, or missing for that particular variable.
# =========================================================

unknown_codes = {

    "first_road_class": [
        -1,
    ],

    "road_type": [
        -1,
        9,
    ],

    "junction_detail": [
        -1,
        99,
    ],

    "junction_control": [
        -1,
        9,
    ],

    "pedestrian_crossing": [
        -1,
        99,
    ],

    "light_conditions": [
        -1,
    ],

    "weather_conditions": [
        -1,
        9,
    ],

    "road_surface_conditions": [
        -1,
        9,
    ],

    "special_conditions_at_site": [
        -1,
        9,
    ],

    "carriageway_hazards": [
        -1,
        99,
    ],

    "urban_or_rural_area": [
        -1,
        3,
    ],
}


rows_before_unknown_removal = len(df)


for variable, codes in unknown_codes.items():

    if variable not in df.columns:
        continue

    df = df[
        ~df[variable].isin(
            codes
        )
    ].copy()


rows_removed_unknown = (
    rows_before_unknown_removal
    - len(df)
)


print(
    f"\nRows removed because of unknown/missing "
    f"categorical values: "
    f"{rows_removed_unknown:,}"
)


# =========================================================
# HANDLE CORE NUMERIC VARIABLES
# =========================================================
#
# Speed limit:
#
# -1 = missing/out of range
# 99 = unknown/self-reported
#
# These are not meaningful values for risk interpretation.
#
# No numerical imputation is used.
# =========================================================

df["speed_limit_model"] = (
    df["speed_limit"]
    .replace(
        {
            -1: np.nan,
            99: np.nan,
        }
    )
)


# Invalid number-of-vehicles values are treated as missing.

df.loc[
    df["number_of_vehicles"] <= 0,
    "number_of_vehicles",
] = np.nan


rows_before_numeric_cleaning = len(df)


df = df[
    df["speed_limit_model"].notna()
    & df["number_of_vehicles"].notna()
].copy()


rows_removed_numeric = (
    rows_before_numeric_cleaning
    - len(df)
)


# =========================================================
# KEEP ONLY REASONABLE SPEED LIMIT VALUES
# =========================================================

valid_speed_limits = [
    20,
    30,
    40,
    50,
    60,
    70,
]


rows_before_speed_validation = len(df)


df = df[
    df["speed_limit_model"].isin(
        valid_speed_limits
    )
].copy()


rows_removed_invalid_speed = (
    rows_before_speed_validation
    - len(df)
)


# =========================================================
# ADD OFFICIAL STATS19 LABELS
# =========================================================
#
# All visible outputs should use these official labels:
#
# - tables
# - figures
# - SHAP interpretation
# - risk profiles
# - Streamlit dashboard
#
# Numeric codes are preserved for modeling.
# =========================================================

df = add_official_labels(
    df
)


# =========================================================
# CREATE ANALYSIS SEVERITY LABEL
# =========================================================

df["severity_label"] = (
    df["severe_crash"]
    .map(
        {
            0: "Slight",
            1: "Serious/Fatal",
        }
    )
)


# =========================================================
# CHECK FOR UNMAPPED LABELS
# =========================================================

label_columns = [
    "collision_severity_label",
    "first_road_class_label",
    "road_type_label",
    "speed_limit_label",
    "junction_detail_label",
    "junction_control_label",
    "pedestrian_crossing_label",
    "light_conditions_label",
    "weather_conditions_label",
    "road_surface_conditions_label",
    "special_conditions_at_site_label",
    "carriageway_hazards_label",
    "urban_or_rural_area_label",
]


unmapped_rows = pd.Series(
    False,
    index=df.index,
)


for column in label_columns:

    if column not in df.columns:
        continue

    unmapped_rows = (
        unmapped_rows
        | df[column]
        .astype(str)
        .str.contains(
            "Unmapped",
            case=False,
            na=False,
        )
    )


rows_removed_unmapped = int(
    unmapped_rows.sum()
)


df = df[
    ~unmapped_rows
].copy()


# =========================================================
# FINAL COLUMN ORDER
# =========================================================

final_columns = [

    # -----------------------------------------------------
    # Basic information
    # -----------------------------------------------------
    "collision_year",

    # -----------------------------------------------------
    # Outcome
    # -----------------------------------------------------
    "collision_severity",
    "collision_severity_label",
    "severe_crash",
    "severity_label",

    # -----------------------------------------------------
    # Traffic exposure/context
    # -----------------------------------------------------
    "number_of_vehicles",

    # -----------------------------------------------------
    # Speed environment
    # -----------------------------------------------------
    "speed_limit",
    "speed_limit_label",
    "speed_limit_model",

    # -----------------------------------------------------
    # Road characteristics
    # -----------------------------------------------------
    "first_road_class",
    "first_road_class_label",

    "road_type",
    "road_type_label",

    # -----------------------------------------------------
    # Junction characteristics
    # -----------------------------------------------------
    "junction_detail",
    "junction_detail_label",

    "junction_control",
    "junction_control_label",

    "pedestrian_crossing",
    "pedestrian_crossing_label",

    # -----------------------------------------------------
    # Environmental conditions
    # -----------------------------------------------------
    "light_conditions",
    "light_conditions_label",

    "weather_conditions",
    "weather_conditions_label",

    "road_surface_conditions",
    "road_surface_conditions_label",

    # -----------------------------------------------------
    # Site / carriageway conditions
    # -----------------------------------------------------
    "special_conditions_at_site",
    "special_conditions_at_site_label",

    "carriageway_hazards",
    "carriageway_hazards_label",

    # -----------------------------------------------------
    # Area
    # -----------------------------------------------------
    "urban_or_rural_area",
    "urban_or_rural_area_label",
]


final_columns = [
    column
    for column in final_columns
    if column in df.columns
]


df_clean = (
    df[
        final_columns
    ]
    .reset_index(
        drop=True
    )
    .copy()
)


# =========================================================
# SAVE CLEAN DATASET
# =========================================================

df_clean.to_csv(
    OUTPUT_FILE,
    index=False,
)


# =========================================================
# CALCULATE FINAL TARGET DISTRIBUTION
# =========================================================

slight_count = int(
    (
        df_clean["severe_crash"]
        == 0
    ).sum()
)


severe_count = int(
    (
        df_clean["severe_crash"]
        == 1
    ).sum()
)


if len(df_clean) > 0:

    severe_percentage = (
        df_clean[
            "severe_crash"
        ].mean()
        * 100
    )

else:

    severe_percentage = 0.0


# =========================================================
# CLEANING SUMMARY
# =========================================================

summary = pd.DataFrame(
    {
        "metric": [

            "Initial sampled rows",

            "Duplicate rows removed",

            "Rows removed for invalid collision severity",

            "Rows removed for true missing values",

            "Rows removed for unknown/missing categorical codes",

            "Rows removed for invalid numeric values",

            "Rows removed for invalid/unknown speed limit",

            "Rows removed because labels were unmapped",

            "Final rows",

            "Final columns",

            "Slight crashes",

            "Serious/Fatal crashes",

            "Serious/Fatal percentage",
        ],

        "value": [

            initial_rows,

            duplicates_before,

            rows_removed_invalid_severity,

            rows_removed_nan,

            rows_removed_unknown,

            rows_removed_numeric,

            rows_removed_invalid_speed,

            rows_removed_unmapped,

            len(df_clean),

            df_clean.shape[1],

            slight_count,

            severe_count,

            round(
                severe_percentage,
                2
            ),
        ],
    }
)


summary.to_csv(
    SUMMARY_FILE,
    index=False,
)


# =========================================================
# PRINT CLEANING SUMMARY
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "CLEANING SUMMARY"
)

print(
    "=" * 70
)


print(
    f"\nInitial sampled rows: "
    f"{initial_rows:,}"
)


print(
    f"Duplicate rows removed: "
    f"{duplicates_before:,}"
)


print(
    f"Invalid severity rows removed: "
    f"{rows_removed_invalid_severity:,}"
)


print(
    f"True missing-value rows removed: "
    f"{rows_removed_nan:,}"
)


print(
    f"Unknown/missing category rows removed: "
    f"{rows_removed_unknown:,}"
)


print(
    f"Invalid numeric rows removed: "
    f"{rows_removed_numeric:,}"
)


print(
    f"Invalid speed-limit rows removed: "
    f"{rows_removed_invalid_speed:,}"
)


print(
    f"Unmapped-label rows removed: "
    f"{rows_removed_unmapped:,}"
)


# =========================================================
# OFFICIAL LABEL CHECK
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "OFFICIAL LABEL CHECK"
)

print(
    "=" * 70
)


for column in label_columns:

    if column not in df_clean.columns:
        continue

    print(
        f"\n{column}"
    )

    print(
        df_clean[
            column
        ]
        .value_counts(
            dropna=False
        )
        .sort_index()
    )


# =========================================================
# FINAL SUMMARY
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "DATA CLEANING COMPLETED"
)

print(
    "=" * 70
)


print(
    f"\nFinal observations: "
    f"{len(df_clean):,}"
)


print(
    f"Final variables: "
    f"{df_clean.shape[1]}"
)


print(
    "\nCrash severity distribution:"
)


print(
    df_clean[
        "severity_label"
    ]
    .value_counts()
)


print(
    f"\nSerious/Fatal percentage: "
    f"{severe_percentage:.2f}%"
)


print(
    "\nNo categorical unknown/missing "
    "values were imputed."
)


print(
    "Unknown/missing categories were "
    "removed from the analysis sample."
)


print(
    "\nNo mean, median, or mode imputation "
    "was applied."
)


print(
    f"\nClean dataset saved to:\n"
    f"{OUTPUT_FILE}"
)


print(
    f"\nCleaning summary saved to:\n"
    f"{SUMMARY_FILE}"
)


print(
    "\nOfficial DfT STATS19 labels are "
    "retained for all human-readable outputs."
)