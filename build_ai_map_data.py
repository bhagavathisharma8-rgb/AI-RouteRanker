import pandas as pd
import os

DATA_PATH = "data"
OUTPUT_FILE = os.path.join(
    DATA_PATH,
    "ai_route_map_data.csv"
)

print("========================================")
print("AI-RouteRanker AI Map Data Builder")
print("========================================")

# --------------------------------------------------
# 1. Load files
# --------------------------------------------------

print("\n[1/5] Loading RouteRanker files...")

geometry = pd.read_csv(
    os.path.join(DATA_PATH, "route_geometry.csv"),
    dtype={"route_id": str}
)

route_profile = pd.read_csv(
    os.path.join(DATA_PATH, "route_profile_clustered.csv"),
    dtype={"route_id": str}
)

classification = pd.read_csv(
    os.path.join(DATA_PATH, "route_classification_inference.csv"),
    dtype={"route_id": str}
)

optimization = pd.read_csv(
    os.path.join(
        DATA_PATH,
        "final_route_optimization_recommendations.csv"
    ),
    dtype={
        "route_id_x": str,
        "route_id_y": str
    }
)

print("Geometry:", geometry.shape)
print("Route profile:", route_profile.shape)
print("Classification:", classification.shape)
print("Optimization:", optimization.shape)


# --------------------------------------------------
# 2. Start with geometry
# --------------------------------------------------

print("\n[2/5] Combining route geometry...")

map_data = geometry[
    [
        "route_id",
        "route_long_name",
        "route_short_name",
        "trip_id",
        "stop_count",
        "coordinates"
    ]
].copy()


# --------------------------------------------------
# 3. Add route profile
# --------------------------------------------------

print("\n[3/5] Adding route profile...")

profile_columns = [
    "route_id",
    "trip_frequency",
    "total_stop_activity",
    "avg_hourly_activity",
    "peak_stop_activity",
    "peak_hour",
    "median_route_distance_km",
    "avg_stops_per_trip",
    "avg_stop_route_overlap",
    "cluster"
]

map_data = map_data.merge(
    route_profile[profile_columns],
    on="route_id",
    how="left"
)


# --------------------------------------------------
# 4. Add classification
# --------------------------------------------------

print("\n[4/5] Adding AI classification...")

classification_columns = [
    "route_id",
    "predicted_performance_class"
]

map_data = map_data.merge(
    classification[classification_columns],
    on="route_id",
    how="left"
)


# --------------------------------------------------
# 5. Add optimization information
# --------------------------------------------------

print("\n[5/5] Adding optimization status...")

# Collect every route appearing in an optimization pair

optimization_route_ids = set(
    optimization["route_id_x"].dropna().astype(str)
).union(
    set(
        optimization["route_id_y"]
        .dropna()
        .astype(str)
    )
)

# High-priority routes
high_priority_ids = set()

high_priority_rows = optimization[
    optimization["final_category"]
    == "High-Priority Review"
]

for _, row in high_priority_rows.iterrows():

    high_priority_ids.add(
        str(row["route_id_x"])
    )

    high_priority_ids.add(
        str(row["route_id_y"])
    )


# Add optimization status
map_data["optimization_status"] = (
    map_data["route_id"]
    .astype(str)
    .apply(
        lambda x:
        "High-Priority Review"
        if x in high_priority_ids
        else (
            "Optimization Candidate"
            if x in optimization_route_ids
            else "No Optimization Candidate"
        )
    )
)


# --------------------------------------------------
# Validation
# --------------------------------------------------

print("\n========================================")
print("VALIDATION")
print("========================================")

print(
    "Final map data shape:",
    map_data.shape
)

print(
    "Unique routes:",
    map_data["route_id"].nunique()
)

print(
    "Missing geometry:",
    map_data["coordinates"].isna().sum()
)

print(
    "Missing classification:",
    map_data[
        "predicted_performance_class"
    ].isna().sum()
)

print("\nOptimization status:")
print(
    map_data[
        "optimization_status"
    ].value_counts()
)

print("\nScheduled intensity:")
print(
    map_data[
        "predicted_performance_class"
    ].value_counts()
)


# --------------------------------------------------
# Save
# --------------------------------------------------

map_data.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========================================")
print("SUCCESS")
print("========================================")

print(
    "Saved:",
    OUTPUT_FILE
)

print(
    "Rows:",
    len(map_data)
)

print(
    "Columns:",
    len(map_data.columns)
)

print("\nFirst 5 rows:")

print(
    map_data.head(5).to_string(
        index=False
    )
)