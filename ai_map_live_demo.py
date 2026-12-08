import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import math


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RouteRanker AI Transit Simulation",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

DATA_PATH = "data"

ROUTES_FILE = f"{DATA_PATH}/routes.txt"
TRIPS_FILE = f"{DATA_PATH}/trips.txt"
STOPS_FILE = f"{DATA_PATH}/stops.txt"
STOP_TIMES_FILE = f"{DATA_PATH}/stop_times.txt"

AI_DATA_FILE = f"{DATA_PATH}/ai_route_map_data.csv"


# ============================================================
# LOAD GTFS DATA
# ============================================================

@st.cache_data
def load_gtfs():

    routes = pd.read_csv(
        ROUTES_FILE,
        dtype=str
    )

    trips = pd.read_csv(
        TRIPS_FILE,
        dtype=str
    )

    stops = pd.read_csv(
        STOPS_FILE,
        dtype=str
    )

    stop_times = pd.read_csv(
        STOP_TIMES_FILE,
        dtype=str
    )

    return (
        routes,
        trips,
        stops,
        stop_times
    )


# ============================================================
# LOAD AI DATA
# ============================================================

@st.cache_data
def load_ai_data():

    return pd.read_csv(
        AI_DATA_FILE,
        dtype={"route_id": str}
    )


routes, trips, stops, stop_times = load_gtfs()

ai_data = load_ai_data()


# ============================================================
# CLEAN IDS
# ============================================================

routes["route_id"] = (
    routes["route_id"]
    .astype(str)
)

trips["route_id"] = (
    trips["route_id"]
    .astype(str)
)

trips["trip_id"] = (
    trips["trip_id"]
    .astype(str)
)

stop_times["trip_id"] = (
    stop_times["trip_id"]
    .astype(str)
)

stop_times["stop_id"] = (
    stop_times["stop_id"]
    .astype(str)
)

stops["stop_id"] = (
    stops["stop_id"]
    .astype(str)
)


# ============================================================
# CREATE REPRESENTATIVE ROUTE GEOMETRY
# ============================================================

@st.cache_data
def build_simulation_routes(
    routes,
    trips,
    stops,
    stop_times
):

    # --------------------------------------------------------
    # Select required columns
    # --------------------------------------------------------

    trip_columns = [
        "trip_id",
        "route_id"
    ]

    trip_data = trips[
        [
            c for c in trip_columns
            if c in trips.columns
        ]
    ].copy()


    stop_time_columns = [
        "trip_id",
        "stop_id",
        "stop_sequence"
    ]

    st_data = stop_times[
        [
            c for c in stop_time_columns
            if c in stop_times.columns
        ]
    ].copy()


    stop_columns = [
        "stop_id",
        "stop_lat",
        "stop_lon"
    ]

    stop_data = stops[
        [
            c for c in stop_columns
            if c in stops.columns
        ]
    ].copy()


    # --------------------------------------------------------
    # Convert sequence and coordinates
    # --------------------------------------------------------

    st_data["stop_sequence"] = pd.to_numeric(
        st_data["stop_sequence"],
        errors="coerce"
    )

    stop_data["stop_lat"] = pd.to_numeric(
        stop_data["stop_lat"],
        errors="coerce"
    )

    stop_data["stop_lon"] = pd.to_numeric(
        stop_data["stop_lon"],
        errors="coerce"
    )


    # --------------------------------------------------------
    # Remove invalid rows
    # --------------------------------------------------------

    st_data = st_data.dropna(
        subset=[
            "trip_id",
            "stop_id",
            "stop_sequence"
        ]
    )

    stop_data = stop_data.dropna(
        subset=[
            "stop_id",
            "stop_lat",
            "stop_lon"
        ]
    )


    # --------------------------------------------------------
    # Connect stop_times → trips
    # --------------------------------------------------------

    merged = st_data.merge(
        trip_data,
        on="trip_id",
        how="inner"
    )


    # --------------------------------------------------------
    # Connect stops
    # --------------------------------------------------------

    merged = merged.merge(
        stop_data,
        on="stop_id",
        how="inner"
    )


    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    merged = merged.sort_values(
        [
            "route_id",
            "trip_id",
            "stop_sequence"
        ]
    )


    # --------------------------------------------------------
    # Count stops per trip
    # --------------------------------------------------------

    trip_counts = (
        merged
        .groupby(
            [
                "route_id",
                "trip_id"
            ]
        )
        .size()
        .reset_index(
            name="stop_count"
        )
    )


    # --------------------------------------------------------
    # Select representative trip
    # with maximum number of stops
    # --------------------------------------------------------

    trip_counts = trip_counts.sort_values(
        [
            "route_id",
            "stop_count"
        ],
        ascending=[
            True,
            False
        ]
    )

    representative_trips = (
        trip_counts
        .drop_duplicates(
            subset=["route_id"]
        )
    )


    # --------------------------------------------------------
    # Keep only representative trips
    # --------------------------------------------------------

    merged = merged.merge(
        representative_trips[
            [
                "route_id",
                "trip_id",
                "stop_count"
            ]
        ],
        on=[
            "route_id",
            "trip_id"
        ],
        how="inner"
    )


    # --------------------------------------------------------
    # Build route dictionary
    # --------------------------------------------------------

    route_map = {}

    for route_id, group in merged.groupby(
        "route_id"
    ):

        group = group.sort_values(
            "stop_sequence"
        )

        coordinates = []

        for _, row in group.iterrows():

            lat = row["stop_lat"]
            lon = row["stop_lon"]

            if (
                pd.notna(lat)
                and pd.notna(lon)
            ):

                coordinates.append(
                    [
                        float(lat),
                        float(lon)
                    ]
                )


        # Remove duplicate consecutive points
        cleaned = []

        for point in coordinates:

            if (
                not cleaned
                or point != cleaned[-1]
            ):

                cleaned.append(point)


        if len(cleaned) >= 2:

            route_map[str(route_id)] = {
                "coordinates": cleaned,
                "trip_id": str(
                    group.iloc[0]["trip_id"]
                ),
                "stop_count": len(cleaned)
            }


    # --------------------------------------------------------
    # Add route names
    # --------------------------------------------------------

    route_names = {}

    for _, row in routes.iterrows():

        route_id = str(
            row["route_id"]
        )

        route_name = "Unknown Route"

        if (
            "route_long_name"
            in routes.columns
        ):

            value = row[
                "route_long_name"
            ]

            if pd.notna(value):

                route_name = str(value)


        route_names[route_id] = route_name


    # --------------------------------------------------------
    # Final route list
    # --------------------------------------------------------

    result = []

    for route_id, info in route_map.items():

        result.append(
            {
                "route_id": route_id,
                "route_name": route_names.get(
                    route_id,
                    "Unknown Route"
                ),
                "coordinates": info[
                    "coordinates"
                ],
                "trip_id": info[
                    "trip_id"
                ],
                "stop_count": info[
                    "stop_count"
                ]
            }
        )


    return result


# ============================================================
# BUILD ROUTES
# ============================================================

simulation_routes = build_simulation_routes(
    routes,
    trips,
    stops,
    stop_times
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title(
    "RouteRanker AI Transit Simulation"
)

st.markdown(
    "Simulated vehicle movement across real GTFS route geometry"
)


# ============================================================
# DISCLAIMER
# ============================================================

st.info(
    "Simulation mode: vehicle positions are generated "
    "from GTFS route geometry for demonstration purposes. "
    "They are not live GPS positions."
)


# ============================================================
# METRICS
# ============================================================

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "GTFS Routes",
        f"{len(routes):,}"
    )


with col2:

    st.metric(
        "Routes With Geometry",
        f"{len(simulation_routes):,}"
    )


with col3:

    if "optimization_status" in ai_data.columns:

        high_priority = (
            ai_data[
                "optimization_status"
            ]
            .astype(str)
            .str.contains(
                "High-Priority",
                case=False,
                na=False
            )
            .sum()
        )

    else:

        high_priority = 0

    st.metric(
        "High-Priority Reviews",
        f"{high_priority:,}"
    )


with col4:

    if "optimization_status" in ai_data.columns:

        candidates = (
            ai_data[
                "optimization_status"
            ]
            .astype(str)
            .str.contains(
                "Optimization Candidate",
                case=False,
                na=False
            )
            .sum()
        )

    else:

        candidates = 0

    st.metric(
        "Optimization Candidates",
        f"{candidates:,}"
    )


st.divider()


# ============================================================
# CHECK
# ============================================================

if not simulation_routes:

    st.error(
        "No valid GTFS route geometry could be generated."
    )

    st.stop()


# ============================================================
# SIMULATION CONTROLS
# ============================================================

st.subheader(
    "Simulation Controls"
)


# ------------------------------------------------------------
# Route selector
# ------------------------------------------------------------

route_options = [
    (
        f"{item['route_id']} — "
        f"{item['route_name']}"
    )
    for item in simulation_routes
]


selected_label = st.selectbox(
    "Select simulated vehicle route",
    route_options
)


selected_index = route_options.index(
    selected_label
)


selected = simulation_routes[
    selected_index
]


selected_route_id = selected[
    "route_id"
]

selected_route_name = selected[
    "route_name"
]

selected_coords = selected[
    "coordinates"
]


# ============================================================
# MOVEMENT SLIDER
# ============================================================

progress = st.slider(
    "Vehicle movement",
    min_value=0,
    max_value=100,
    value=0,
    step=1
)


# ============================================================
# INTERPOLATION
# ============================================================

def get_vehicle_position(
    coordinates,
    progress
):

    if not coordinates:

        return None


    if len(coordinates) == 1:

        return coordinates[0]


    exact = (
        progress / 100
    ) * (
        len(coordinates) - 1
    )


    index = int(
        math.floor(exact)
    )


    fraction = (
        exact - index
    )


    if index >= (
        len(coordinates) - 1
    ):

        return coordinates[-1]


    lat1, lon1 = coordinates[
        index
    ]

    lat2, lon2 = coordinates[
        index + 1
    ]


    lat = (
        lat1
        + (
            lat2 - lat1
        ) * fraction
    )


    lon = (
        lon1
        + (
            lon2 - lon1
        ) * fraction
    )


    return [
        lat,
        lon
    ]


vehicle_position = get_vehicle_position(
    selected_coords,
    progress
)


# ============================================================
# MAP
# ============================================================

if vehicle_position:

    center = vehicle_position

else:

    center = [
        28.6139,
        77.2090
    ]


m = folium.Map(
    location=center,
    zoom_start=11,
    tiles=None,
    control_scale=True
)


# ============================================================
# STANDARD
# ============================================================

folium.TileLayer(
    tiles="OpenStreetMap",
    name="Standard"
).add_to(m)


# ============================================================
# SATELLITE
# ============================================================

folium.TileLayer(
    tiles=(
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/"
        "{z}/{y}/{x}"
    ),
    attr="Esri",
    name="Satellite"
).add_to(m)


# ============================================================
# DARK
# ============================================================

folium.TileLayer(
    tiles=(
        "https://{s}.basemaps.cartocdn.com/"
        "dark_all/{z}/{x}/{y}{r}.png"
    ),
    attr="CartoDB",
    name="Dark"
).add_to(m)


# ============================================================
# ROUTE LINE
# ============================================================

folium.PolyLine(
    selected_coords,
    color="#1565C0",
    weight=6,
    opacity=0.85,
    tooltip=(
        f"Route {selected_route_id} — "
        f"{selected_route_name}"
    )
).add_to(m)


# ============================================================
# START
# ============================================================

folium.CircleMarker(
    location=selected_coords[0],
    radius=7,
    color="#2E7D32",
    fill=True,
    fill_opacity=1,
    tooltip="Route Start"
).add_to(m)


# ============================================================
# END
# ============================================================

folium.CircleMarker(
    location=selected_coords[-1],
    radius=7,
    color="#C62828",
    fill=True,
    fill_opacity=1,
    tooltip="Route End"
).add_to(m)


# ============================================================
# ROUTE POINTS
# ============================================================

point_step = max(
    1,
    len(selected_coords) // 25
)


for i, point in enumerate(
    selected_coords
):

    if i % point_step == 0:

        folium.CircleMarker(
            location=point,
            radius=2,
            color="#555555",
            fill=True,
            fill_opacity=0.6
        ).add_to(m)


# ============================================================
# SIMULATED VEHICLE
# ============================================================

if vehicle_position:

    vehicle_html = """
    <div style="
        width:18px;
        height:18px;
        border-radius:50%;
        background:#1565C0;
        border:3px solid white;
        box-shadow:0 0 8px rgba(0,0,0,0.45);
    ">
    </div>
    """

    icon = folium.DivIcon(
        html=vehicle_html,
        icon_size=(24, 24),
        icon_anchor=(12, 12)
    )

    folium.Marker(
        location=vehicle_position,
        icon=icon,
        tooltip=(
            f"Simulated Vehicle | "
            f"Route {selected_route_id} | "
            f"Progress {progress}%"
        )
    ).add_to(m)


# ============================================================
# LAYER CONTROL
# ============================================================

folium.LayerControl(
    collapsed=False
).add_to(m)


# ============================================================
# DISPLAY
# ============================================================

st_folium(
    m,
    width=None,
    height=650,
    returned_objects=[]
)


# ============================================================
# VEHICLE STATUS
# ============================================================

st.divider()

st.subheader(
    "Vehicle Simulation Status"
)


a, b, c = st.columns(3)


with a:

    st.metric(
        "Route",
        selected_route_id
    )


with b:

    st.metric(
        "Simulation Progress",
        f"{progress}%"
    )


with c:

    st.metric(
        "Route Points",
        f"{len(selected_coords):,}"
    )


# ============================================================
# AI INTELLIGENCE
# ============================================================

route_ai = ai_data[
    ai_data["route_id"]
    .astype(str)
    == selected_route_id
]


if not route_ai.empty:

    row = route_ai.iloc[0]

    st.subheader(
        "AI Route Intelligence"
    )


    x1, x2, x3, x4 = st.columns(4)


    with x1:

        if (
            "predicted_performance_class"
            in row.index
        ):

            value = row[
                "predicted_performance_class"
            ]

            if pd.isna(value):

                value = "N/A"

        else:

            value = "N/A"


        st.metric(
            "Scheduled Intensity",
            str(value)
        )


    with x2:

        if "trip_frequency" in row.index:

            value = row[
                "trip_frequency"
            ]

            if pd.notna(value):

                value = (
                    f"{float(value):,.0f}"
                )

            else:

                value = "N/A"

        else:

            value = "N/A"


        st.metric(
            "Trip Frequency",
            value
        )


    with x3:

        if (
            "total_stop_activity"
            in row.index
        ):

            value = row[
                "total_stop_activity"
            ]

            if pd.notna(value):

                value = (
                    f"{float(value):,.0f}"
                )

            else:

                value = "N/A"

        else:

            value = "N/A"


        st.metric(
            "Scheduled Stop Activity",
            value
        )


    with x4:

        if "optimization_status" in row.index:

            value = row[
                "optimization_status"
            ]

            if pd.isna(value):

                value = (
                    "No Optimization Candidate"
                )

        else:

            value = (
                "No Optimization Candidate"
            )


        st.metric(
            "Optimization Status",
            str(value)
        )


# ============================================================
# EXPLANATION
# ============================================================

st.divider()

st.subheader(
    "Simulation Explanation"
)

st.write(
    "RouteRanker uses the ordered GTFS stop sequence "
    "to create a representative route path. The blue "
    "vehicle marker is then moved between those real "
    "GTFS coordinates using the simulation control."
)


# ============================================================
# DISCLAIMER
# ============================================================

st.caption(
    "This is a demonstration simulation. Vehicle "
    "positions are not live GPS positions. GTFS-derived "
    "scheduled stop-time activity is not passenger "
    "ridership. The simulation does not represent actual "
    "traffic, vehicle capacity, or real-time passenger demand."
)