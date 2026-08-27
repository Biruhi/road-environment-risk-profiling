from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

INPUT_FILE = (
    DATA_DIR
    / "dft-road-casualty-statistics-collision-last-5-years.csv"
)

OUTPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_10000.csv"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# SETTINGS
# =========================================================

SAMPLE_SIZE = 10_000
RANDOM_STATE = 42


# =========================================================
# VARIABLES USED
# =========================================================

VARIABLES = [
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


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 70)
print("STATS19 ROAD-ENVIRONMENT DATA PREPARATION")
print("=" * 70)

print("\nLoading original STATS19 collision dataset...")

df = pd.read_csv(
    INPUT_FILE,
    usecols=VARIABLES,
)

print(
    f"Original rows: {len(df):,}"
)


# =========================================================
# CREATE BINARY SEVERITY TARGET
# =========================================================
#
# Official collision severity:
# 1 = Fatal
# 2 = Serious
# 3 = Slight
#
# New target:
# 1 = Serious/Fatal
# 0 = Slight
# =========================================================

df = df[
    df["collision_severity"].isin(
        [1, 2, 3]
    )
].copy()

df["severe_crash"] = (
    df["collision_severity"]
    .isin([1, 2])
    .astype(int)
)


# =========================================================
# STRATIFIED 10,000-ROW SAMPLE
# =========================================================

if len(df) < SAMPLE_SIZE:

    raise ValueError(
        f"Dataset contains only {len(df):,} valid rows, "
        f"which is smaller than the requested {SAMPLE_SIZE:,}."
    )


sample_df, _ = train_test_split(
    df,
    train_size=SAMPLE_SIZE,
    stratify=df["severe_crash"],
    random_state=RANDOM_STATE,
)


sample_df = sample_df.reset_index(
    drop=True
)


# =========================================================
# SAVE SAMPLE
# =========================================================

sample_df.to_csv(
    OUTPUT_FILE,
    index=False,
)


# =========================================================
# SUMMARY
# =========================================================

severity_counts = (
    sample_df["severe_crash"]
    .value_counts()
    .sort_index()
)

severity_percent = (
    sample_df["severe_crash"]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)


print("\n" + "=" * 70)
print("10,000-ROW SAMPLE CREATED")
print("=" * 70)

print(
    f"\nRows saved: {len(sample_df):,}"
)

print(
    f"Columns saved: {sample_df.shape[1]}"
)

print("\nTarget distribution:")

print(
    f"Slight crashes (0): "
    f"{severity_counts.get(0, 0):,} "
    f"({severity_percent.get(0, 0):.2f}%)"
)

print(
    f"Serious/Fatal crashes (1): "
    f"{severity_counts.get(1, 0):,} "
    f"({severity_percent.get(1, 0):.2f}%)"
)

print(
    f"\nSaved to:\n{OUTPUT_FILE}"
)

print("\nData preparation completed successfully.")