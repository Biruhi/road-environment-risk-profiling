from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

INPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_clean.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "exploratory_risk_summary.csv"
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
print("EXPLORATORY ROAD-ENVIRONMENT RISK ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"\nRows loaded: {len(df):,}"
)

print(
    f"Columns loaded: {df.shape[1]}"
)


# =========================================================
# HELPER FUNCTION
# =========================================================

def severe_rate_table(
    data,
    group_column,
    display_name
):
    """
    Calculate crash count and serious/fatal crash rate
    for a categorical road/environment variable.
    """

    summary = (
        data
        .groupby(
            group_column,
            dropna=False
        )
        .agg(
            collisions=(
                "severe_crash",
                "size"
            ),
            severe_crashes=(
                "severe_crash",
                "sum"
            ),
            severe_crash_rate=(
                "severe_crash",
                "mean"
            ),
        )
        .reset_index()
    )

    summary[
        "severe_crash_rate_percent"
    ] = (
        summary[
            "severe_crash_rate"
        ]
        * 100
    )

    summary[
        "variable"
    ] = display_name

    summary = summary.rename(
        columns={
            group_column:
                "category"
        }
    )

    return summary[
        [
            "variable",
            "category",
            "collisions",
            "severe_crashes",
            "severe_crash_rate_percent",
        ]
    ]


def save_rate_bar_chart(
    summary,
    title,
    xlabel,
    filename
):
    """
    Save severe-crash rate bar chart.
    """

    plot_df = summary.sort_values(
        "severe_crash_rate_percent",
        ascending=True
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.barh(
        plot_df["category"],
        plot_df[
            "severe_crash_rate_percent"
        ]
    )

    plt.xlabel(
        "Serious/Fatal Crash Rate (%)"
    )

    plt.ylabel(
        xlabel
    )

    plt.title(
        title
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR
        / filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# =========================================================
# 1. CRASH SEVERITY DISTRIBUTION
# =========================================================

severity_counts = (
    df[
        "severity_label"
    ]
    .value_counts()
)

plt.figure(
    figsize=(7, 5)
)

plt.bar(
    severity_counts.index,
    severity_counts.values
)

plt.ylabel(
    "Number of Collisions"
)

plt.xlabel(
    "Crash Severity"
)

plt.title(
    "Crash Severity Distribution"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "01_crash_severity_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 2. SPEED LIMIT
# =========================================================

speed_summary = (
    df
    .groupby(
        "speed_limit_label"
    )
    .agg(
        collisions=(
            "severe_crash",
            "size"
        ),
        severe_crashes=(
            "severe_crash",
            "sum"
        ),
        severe_crash_rate=(
            "severe_crash",
            "mean"
        ),
    )
    .reset_index()
)

speed_summary[
    "severe_crash_rate_percent"
] = (
    speed_summary[
        "severe_crash_rate"
    ]
    * 100
)

speed_summary = speed_summary.sort_values(
    "speed_limit_model"
    if "speed_limit_model"
    in speed_summary.columns
    else "speed_limit_label"
)

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    speed_summary[
        "speed_limit_label"
    ],
    speed_summary[
        "severe_crash_rate_percent"
    ]
)

plt.xlabel(
    "Speed Limit"
)

plt.ylabel(
    "Serious/Fatal Crash Rate (%)"
)

plt.title(
    "Serious/Fatal Crash Rate by Speed Limit"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "02_severity_by_speed_limit.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 3. ROAD TYPE
# =========================================================

road_type_summary = severe_rate_table(
    df,
    "road_type_label",
    "Road type"
)

save_rate_bar_chart(
    road_type_summary,
    "Serious/Fatal Crash Rate by Road Type",
    "Road Type",
    "03_severity_by_road_type.png"
)


# =========================================================
# 4. LIGHT CONDITIONS
# =========================================================

light_summary = severe_rate_table(
    df,
    "light_conditions_label",
    "Light conditions"
)

save_rate_bar_chart(
    light_summary,
    "Serious/Fatal Crash Rate by Light Conditions",
    "Light Conditions",
    "04_severity_by_light_conditions.png"
)


# =========================================================
# 5. WEATHER CONDITIONS
# =========================================================

weather_summary = severe_rate_table(
    df,
    "weather_conditions_label",
    "Weather conditions"
)

save_rate_bar_chart(
    weather_summary,
    "Serious/Fatal Crash Rate by Weather Conditions",
    "Weather Conditions",
    "05_severity_by_weather_conditions.png"
)


# =========================================================
# 6. ROAD SURFACE CONDITIONS
# =========================================================

surface_summary = severe_rate_table(
    df,
    "road_surface_conditions_label",
    "Road surface conditions"
)

save_rate_bar_chart(
    surface_summary,
    "Serious/Fatal Crash Rate by Road Surface Conditions",
    "Road Surface Conditions",
    "06_severity_by_road_surface.png"
)


# =========================================================
# 7. URBAN / RURAL
# =========================================================

urban_rural_summary = severe_rate_table(
    df,
    "urban_or_rural_area_label",
    "Urban or rural area"
)

save_rate_bar_chart(
    urban_rural_summary,
    "Serious/Fatal Crash Rate by Urban/Rural Area",
    "Area Type",
    "07_severity_by_urban_rural.png"
)


# =========================================================
# 8. FIRST ROAD CLASS
# =========================================================

road_class_summary = severe_rate_table(
    df,
    "first_road_class_label",
    "First road class"
)

save_rate_bar_chart(
    road_class_summary,
    "Serious/Fatal Crash Rate by First Road Class",
    "First Road Class",
    "08_severity_by_road_class.png"
)


# =========================================================
# 9. JUNCTION DETAIL
# =========================================================

junction_summary = severe_rate_table(
    df,
    "junction_detail_label",
    "Junction detail"
)

save_rate_bar_chart(
    junction_summary,
    "Serious/Fatal Crash Rate by Junction Detail",
    "Junction Detail",
    "09_severity_by_junction_detail.png"
)


# =========================================================
# 10. NUMBER OF VEHICLES
# =========================================================

vehicle_summary = (
    df
    .groupby(
        "number_of_vehicles"
    )
    .agg(
        collisions=(
            "severe_crash",
            "size"
        ),
        severe_crashes=(
            "severe_crash",
            "sum"
        ),
        severe_crash_rate=(
            "severe_crash",
            "mean"
        ),
    )
    .reset_index()
)

vehicle_summary[
    "severe_crash_rate_percent"
] = (
    vehicle_summary[
        "severe_crash_rate"
    ]
    * 100
)

vehicle_summary = vehicle_summary[
    vehicle_summary[
        "collisions"
    ] >= 20
].copy()

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    vehicle_summary[
        "number_of_vehicles"
    ],
    vehicle_summary[
        "severe_crash_rate_percent"
    ],
    marker="o"
)

plt.xlabel(
    "Number of Vehicles Involved"
)

plt.ylabel(
    "Serious/Fatal Crash Rate (%)"
)

plt.title(
    "Serious/Fatal Crash Rate by Number of Vehicles"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "10_severity_by_number_of_vehicles.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# COMBINE EXPLORATORY TABLES
# =========================================================

all_summaries = [
    road_type_summary,
    light_summary,
    weather_summary,
    surface_summary,
    urban_rural_summary,
    road_class_summary,
    junction_summary,
]


combined_summary = pd.concat(
    all_summaries,
    ignore_index=True
)


combined_summary = combined_summary.sort_values(
    [
        "variable",
        "severe_crash_rate_percent"
    ],
    ascending=[
        True,
        False
    ]
)


combined_summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# =========================================================
# PRINT HIGHEST OBSERVED RATES
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "HIGHEST OBSERVED SERIOUS/FATAL CRASH RATES"
)

print(
    "=" * 70
)


for variable in (
    combined_summary[
        "variable"
    ].unique()
):

    temp = (
        combined_summary[
            combined_summary[
                "variable"
            ]
            == variable
        ]
        .sort_values(
            "severe_crash_rate_percent",
            ascending=False
        )
        .head(3)
    )

    print(
        f"\n{variable}:"
    )

    for _, row in temp.iterrows():

        print(
            f"  {row['category']}: "
            f"{row['severe_crash_rate_percent']:.2f}% "
            f"(n={int(row['collisions'])})"
        )


# =========================================================
# FINISHED
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "EXPLORATORY ANALYSIS COMPLETED"
)

print(
    "=" * 70
)

print(
    f"\nSummary table saved to:\n"
    f"{SUMMARY_FILE}"
)

print(
    f"\nFigures saved to:\n"
    f"{FIGURES_DIR}"
)