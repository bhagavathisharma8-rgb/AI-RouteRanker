import pandas as pd
import os

DATA_PATH = "data"
OUTPUT_FILE = os.path.join(DATA_PATH, "route_geometry.csv")

print("========================================")
print("AI-RouteRanker Route Geometry Builder")
print("========================================")

# --------------------------------------------------
# 1. Load routes
# --------------------------------------------------

print("\n[1/5] Loading routes.txt...")

routes = pd.read_csv(
    os.path.join(DATA_PATH, "routes.txt"),
    usecols=["route_id", "route_long_name", "route_short_name"],
    dtype={
        "route_id": str,
        "route_long_name": str,
        "route_short_name": str
    }
)

print("Routes loaded:", len(routes))


# --------------------------------------------------
# 2. Load trips
# --------------------------------------------------

print("\n[2/5] Loading trips.txt...")

trips = pd.read_csv(
    os.path.join(DATA_PATH, "trips.txt"),
    usecols=["route_id", "trip_id"],
    dtype={
        "route_id": str,
        "trip_id": str
    }
)

print("Trips loaded:", len(trips))


# --------------------------------------------------
# 3. Load stops
# --------------------------------------------------

print("\n[3/5] Loading stops.txt...")

stops = pd.read_csv(
    os.path.join(DATA_PATH, "stops.txt"),
    usecols=["stop_id", "stop_name", "stop_lat", "stop_lon"],
    dtype={
        "stop_id": str,
        "stop_name": str,
        "stop_lat": float,
        "stop_lon": float
    }
)

print("Stops loaded:", len(stops))


# --------------------------------------------------
# 4. Process stop_times in chunks
# --------------------------------------------------

print("\n[4/5] Processing stop_times.txt...")
print("This may take some time because the file is large.")

route_trip_stop_data = []

chunk_size = 250000

for chunk_number, chunk in enumerate(
    pd.read_csv(
        os.path.join(DATA_PATH, "stop_times.txt"),
        usecols=["trip_id", "stop_id", "stop_sequence"],
        dtype={
            "trip_id": str,
            "stop_id": str,
            "stop_sequence": int
        },
        chunksize=chunk_size
    ),
    start=1
):

    print(f"  Processing chunk {chunk_number}...")

    # Connect stop_times to route information
    chunk = chunk.merge(
        trips,
        on="trip_id",
        how="left"
    )

    # Connect stop_times to coordinates
    chunk = chunk.merge(
        stops,
        on="stop_id",
        how="left"
    )

    # Remove rows where route or coordinates are missing
    chunk = chunk.dropna(
        subset=["route_id", "stop_lat", "stop_lon"]
    )

    route_trip_stop_data.append(
        chunk[
            [
                "route_id",
                "trip_id",
                "stop_sequence",
                "stop_id",
                "stop_name",
                "stop_lat",
                "stop_lon"
            ]
        ]
    )


# Combine all chunks
stop_data = pd.concat(
    route_trip_stop_data,
    ignore_index=True
)

print("\nTotal reconstructed stop records:", len(stop_data))


# --------------------------------------------------
# 5. Select representative trip per route
# --------------------------------------------------

print("\n[5/5] Building representative route geometry...")

# Number of stops in every trip
trip_lengths = (
    stop_data
    .groupby(["route_id", "trip_id"])
    .size()
    .reset_index(name="stop_count")
)

# For every route, select the trip containing
# the largest number of stops.
representative_trips = (
    trip_lengths
    .sort_values(
        ["route_id", "stop_count"],
        ascending=[True, False]
    )
    .drop_duplicates(
        subset=["route_id"],
        keep="first"
    )
)

print(
    "Representative trips selected:",
    len(representative_trips)
)


# Keep only representative trips
geometry_data = stop_data.merge(
    representative_trips[
        ["route_id", "trip_id", "stop_count"]
    ],
    on=["route_id", "trip_id"],
    how="inner"
)

# Sort stops according to GTFS stop sequence
geometry_data = geometry_data.sort_values(
    ["route_id", "stop_sequence"]
)


# --------------------------------------------------
# Create coordinate string
# --------------------------------------------------

route_records = []

for route_id, group in geometry_data.groupby("route_id"):

    group = group.sort_values("stop_sequence")

    coordinates = []

    for _, row in group.iterrows():

        lat = row["stop_lat"]
        lon = row["stop_lon"]

        coordinates.append(
            f"{lat:.6f},{lon:.6f}"
        )

    route_name_row = routes[
        routes["route_id"] == route_id
    ]

    if len(route_name_row) > 0:

        route_long_name = route_name_row.iloc[0][
            "route_long_name"
        ]

        route_short_name = route_name_row.iloc[0][
            "route_short_name"
        ]

    else:

        route_long_name = ""
        route_short_name = ""

    route_records.append(
        {
            "route_id": route_id,
            "route_long_name": route_long_name,
            "route_short_name": route_short_name,
            "trip_id": group["trip_id"].iloc[0],
            "stop_count": len(group),
            "coordinates": "|".join(coordinates)
        }
    )


route_geometry = pd.DataFrame(route_records)


# --------------------------------------------------
# Save result
# --------------------------------------------------

route_geometry.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========================================")
print("Route geometry successfully created!")
print("========================================")

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nRoutes with geometry:")
print(len(route_geometry))

print("\nColumns:")
print(route_geometry.columns.tolist())

print("\nFirst 5 routes:")
print(
    route_geometry.head(5).to_string(
        index=False
    )
)

print("\nDone.")