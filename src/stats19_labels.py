# =========================================================
# OFFICIAL STATS19 LABELS
# Source:
# Department for Transport
# Road Safety Open Dataset Data Guide 2025
#
# These mappings must be used consistently in:
# - data preparation
# - tables
# - figures
# - SHAP interpretation
# - risk profiles
# - Streamlit dashboard
# =========================================================


# =========================================================
# COLLISION SEVERITY
# =========================================================

COLLISION_SEVERITY_LABELS = {
    1: "Fatal",
    2: "Serious",
    3: "Slight",
}


# =========================================================
# BINARY SEVERITY TARGET
# =========================================================
# This is our analysis-derived target, not an original
# STATS19 coded field.

SEVERE_CRASH_LABELS = {
    0: "Slight",
    1: "Serious/Fatal",
}


# =========================================================
# FIRST ROAD CLASS
# =========================================================

FIRST_ROAD_CLASS_LABELS = {
    1: "Motorway",
    2: "A(M)",
    3: "A",
    4: "B",
    5: "C",
    6: "Unclassified",
    -1: "Data missing or out of range",
}


# =========================================================
# ROAD TYPE
# =========================================================

ROAD_TYPE_LABELS = {
    1: "Roundabout",
    2: "One way street",
    3: "Dual carriageway",
    6: "Single carriageway",
    7: "Slip road",
    9: "Unknown",
    12: "One way street/Slip road",
    -1: "Data missing or out of range",
}


# =========================================================
# SPEED LIMIT
# =========================================================
# Official valid public-highway values:
# 20, 30, 40, 50, 60, 70
#
# 99 = unknown (self reported)
# -1 = data missing or out of range

SPEED_LIMIT_LABELS = {
    20: "20 mph",
    30: "30 mph",
    40: "40 mph",
    50: "50 mph",
    60: "60 mph",
    70: "70 mph",
    99: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# JUNCTION DETAIL
# 2024 STATS19 SPECIFICATION
# =========================================================
# Your uploaded 2021–2025 collision file uses these
# harmonized 2024-specification codes.

JUNCTION_DETAIL_LABELS = {
    0: "Not at junction or within 20 metres",
    13: "T or staggered junction",
    16: "Crossroads",
    17: "Junction with more than four arms (not roundabout)",
    18: "Using private drive or entrance",
    19: "Other junction",
    99: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# JUNCTION CONTROL
# =========================================================

JUNCTION_CONTROL_LABELS = {
    0: "Not at junction or within 20 metres",
    1: "Authorised person",
    2: "Auto traffic signal",
    3: "Stop sign",
    4: "Give way or uncontrolled",
    9: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# PEDESTRIAN CROSSING
# 2024 STATS19 SPECIFICATION
# =========================================================

PEDESTRIAN_CROSSING_LABELS = {
    0: "No physical crossing facility within 50m",
    11: "Human crossing control by school crossing patrol",
    12: "Human crossing control by other authorised person",
    13: "Zebra crossing",
    14: (
        "Pedestrian light crossing "
        "(pelican or puffin or toucan or similar)"
    ),
    15: "Pedestrian phase at traffic signal",
    16: "Footbridge or subway",
    17: "Central refuge - no other controls",
    99: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# LIGHT CONDITIONS
# =========================================================

LIGHT_CONDITIONS_LABELS = {
    1: "Daylight",
    4: "Darkness - lights lit",
    5: "Darkness - lights unlit",
    6: "Darkness - no lighting",
    7: "Darkness - lighting unknown",
    -1: "Data missing or out of range",
}


# =========================================================
# WEATHER CONDITIONS
# =========================================================

WEATHER_CONDITIONS_LABELS = {
    1: "Fine no high winds",
    2: "Raining no high winds",
    3: "Snowing no high winds",
    4: "Fine + high winds",
    5: "Raining + high winds",
    6: "Snowing + high winds",
    7: "Fog or mist",
    8: "Other",
    9: "Unknown",
    -1: "Data missing or out of range",
}


# =========================================================
# ROAD SURFACE CONDITIONS
# =========================================================

ROAD_SURFACE_CONDITIONS_LABELS = {
    1: "Dry",
    2: "Wet or damp",
    3: "Snow",
    4: "Frost or ice",
    5: "Flood over 3cm. deep",
    6: "Oil or diesel",
    7: "Mud",
    9: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# SPECIAL CONDITIONS AT SITE
# =========================================================

SPECIAL_CONDITIONS_AT_SITE_LABELS = {
    0: "None",
    1: "Auto traffic signal - out",
    2: "Auto signal part defective",
    3: "Road sign or marking defective or obscured",
    4: "Roadworks",
    5: "Road surface defective",
    6: "Oil or diesel",
    7: "Mud",
    9: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# CARRIAGEWAY HAZARDS
# 2024 STATS19 SPECIFICATION
# =========================================================

CARRIAGEWAY_HAZARDS_LABELS = {
    0: "None",
    11: "Defective traffic signals",
    12: (
        "Permanent road signing or markings "
        "defective or obscured or inadequate"
    ),
    13: "Roadworks",
    14: "Oil or diesel",
    15: "Mud",
    16: "Dislodged vehicle load in carriageway",
    17: "Other object in carriageway",
    18: "Involvement with previous collision",
    19: "Pedestrian in carriageway - not injured",
    20: "Any animal in carriageway (except ridden horse)",
    21: "Poor or defective road surface",
    99: "Unknown (self reported)",
    -1: "Data missing or out of range",
}


# =========================================================
# URBAN OR RURAL AREA
# =========================================================

URBAN_OR_RURAL_AREA_LABELS = {
    1: "Urban",
    2: "Rural",
    3: "Unallocated",
    -1: "Data missing or out of range",
}


# =========================================================
# MASTER LABEL DICTIONARY
# =========================================================
# This allows other scripts to access mappings by the
# original STATS19 variable name.

STATS19_LABELS = {
    "collision_severity":
        COLLISION_SEVERITY_LABELS,

    "severe_crash":
        SEVERE_CRASH_LABELS,

    "first_road_class":
        FIRST_ROAD_CLASS_LABELS,

    "road_type":
        ROAD_TYPE_LABELS,

    "speed_limit":
        SPEED_LIMIT_LABELS,

    "junction_detail":
        JUNCTION_DETAIL_LABELS,

    "junction_control":
        JUNCTION_CONTROL_LABELS,

    "pedestrian_crossing":
        PEDESTRIAN_CROSSING_LABELS,

    "light_conditions":
        LIGHT_CONDITIONS_LABELS,

    "weather_conditions":
        WEATHER_CONDITIONS_LABELS,

    "road_surface_conditions":
        ROAD_SURFACE_CONDITIONS_LABELS,

    "special_conditions_at_site":
        SPECIAL_CONDITIONS_AT_SITE_LABELS,

    "carriageway_hazards":
        CARRIAGEWAY_HAZARDS_LABELS,

    "urban_or_rural_area":
        URBAN_OR_RURAL_AREA_LABELS,
}


# =========================================================
# VARIABLE DISPLAY NAMES
# =========================================================
# These are human-readable variable names for figures,
# tables, SHAP outputs, and interpretation.

VARIABLE_DISPLAY_NAMES = {
    "collision_year":
        "Collision year",

    "collision_severity":
        "Collision severity",

    "severe_crash":
        "Crash severity",

    "number_of_vehicles":
        "Number of vehicles",

    "first_road_class":
        "First road class",

    "road_type":
        "Road type",

    "speed_limit":
        "Speed limit",

    "junction_detail":
        "Junction detail",

    "junction_control":
        "Junction control",

    "pedestrian_crossing":
        "Pedestrian crossing",

    "light_conditions":
        "Light conditions",

    "weather_conditions":
        "Weather conditions",

    "road_surface_conditions":
        "Road surface conditions",

    "special_conditions_at_site":
        "Special conditions at site",

    "carriageway_hazards":
        "Carriageway hazards",

    "urban_or_rural_area":
        "Urban or rural area",
}


# =========================================================
# HELPER FUNCTION
# =========================================================

def get_official_label(variable, code):
    """
    Return the official STATS19 label for a coded value.

    Example
    -------
    get_official_label("road_type", 6)

    Returns
    -------
    "Single carriageway"
    """

    mapping = STATS19_LABELS.get(
        variable,
        {}
    )

    return mapping.get(
        code,
        f"Unmapped code ({code})"
    )


# =========================================================
# APPLY LABELS TO A DATAFRAME
# =========================================================

def add_official_labels(df):
    """
    Add official-label columns to a pandas DataFrame.

    Original coded variables are preserved.

    Example:
        road_type
        road_type_label
    """

    df = df.copy()

    for variable, mapping in STATS19_LABELS.items():

        if variable not in df.columns:
            continue

        label_column = (
            f"{variable}_label"
        )

        df[label_column] = (
            df[variable]
            .map(mapping)
            .fillna(
                "Unmapped or missing"
            )
        )

    return df