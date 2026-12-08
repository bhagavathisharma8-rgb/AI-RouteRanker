import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import re


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RouteRanker AI Map",
    page_icon=None,
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .sub-title {
        color: #6b7280;
        font-size: 15px;
        margin-bottom: 18px;
    }

    .info-card {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        background: white;
    }

    .metric-card {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 12px;
        background: white;
        text-align: center;
    }

    .metric-value {
        font-size: 24px;
        font-weight: 700;
    }

    .metric-label {
        font-size: 12px;
        color: #6b7280;
    }

    .simulated-badge {
        display: inline-block;
        padding: 4px 9px;
        border-radius: 6px;
        background: #f1f5f9;
        color: #334155;
        font-size: 11px;
        font-weight: 600;
        margin-top: 5px;
    }

    .disclaimer {
        background: #f8fafc;
        border-left: 4px solid #64748b;
        padding: 12px;
        border-radius: 6px;
        font-size: 13px;
        color: #475569;
        margin-top: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">RouteRanker AI Transit Map</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Interactive GTFS route geometry with AI classification, '
    'optimization review signals, and simulated vehicle positions'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = "data"


@st.cache_data
def load_data():

    geometry = pd.read_csv(
        f"{DATA_PATH}/route_geometry.csv",
        dtype={"route_id": str}
    )

    ai_data = pd.read_csv(
        f"{DATA_PATH}/ai_route_map_data.csv",
        dtype={"route_id": str}
    )

    return geometry, ai_data


try:

    geometry, ai_data = load_data()

except Exception as e:

    st.error("Unable to load RouteRanker map data.")

    st.code(str(e))

    st.stop()


# ============================================================
# CLEAN DATA
# ============================================================

ai_data["route_id"] = (
    ai_data["route_id"]
    .astype(str)
)

ai_data["route_long_name"] = (
    ai_data["route_long_name"]
    .fillna("Unnamed Route")
    .astype(str)
)

ai_data["predicted_performance_class"] = (
    ai_data["predicted_performance_class"]
    .fillna("Unknown")
    .astype(str)
)

ai_data["optimization_status"] = (
    ai_data["optimization_status"]
    .fillna("No Optimization Candidate")
    .astype(str)
)


# ============================================================
# COORDINATE PARSER
# ============================================================

def parse_coordinates(value):

    if pd.isna(value):
        return []

    text = str(value).strip()

    if not text:
        return []

    text = text.replace("[", "")
    text = text.replace("]", "")
    text = text.replace("(", "")
    text = text.replace(")", "")
    text = text.replace("'", "")
    text = text.replace('"', "")

    parts = re.split(
        r"[;|]",
        text
    )

    coordinates = []

    for part in parts:

        part = part.strip()

        if not part:
            continue

        values = part.split(",")

        if len(values) < 2:
            continue

        try:

            lat = float(
                values[0].strip()
            )

            lon = float(
                values[1].strip()
            )

            if (
                6 <= lat <= 38
                and
                68 <= lon <= 98
            ):

                coordinates.append(
                    [lat, lon]
                )

        except ValueError:

            continue

    return coordinates


# ============================================================
# PREPARE COORDINATES
# ============================================================

@st.cache_data
def prepare_coordinates(data):

    result = data.copy()

    result["map_coordinates"] = (
        result["coordinates"]
        .apply(parse_coordinates)
    )

    return result


ai_data = prepare_coordinates(
    ai_data
)


# ============================================================
# KPI VALUES
# ============================================================

total_routes = len(ai_data)

high_priority = (
    ai_data["optimization_status"]
    == "High-Priority Review"
).sum()

optimization_candidates = (
    ai_data["optimization_status"]
    == "Optimization Candidate"
).sum()

routes_with_geometry = (
    ai_data["map_coordinates"]
    .apply(len)
    .gt(1)
).sum()


# ============================================================
# KPI ROW
# ============================================================

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-value">
                {total_routes:,}
            </div>

            <div class="metric-label">
                GTFS Routes
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with c2:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-value">
                {routes_with_geometry:,}
            </div>

            <div class="metric-label">
                Routes With Geometry
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with c3:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-value">
                {high_priority:,}
            </div>

            <div class="metric-label">
                High-Priority Reviews
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with c4:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-value">
                {optimization_candidates:,}
            </div>

            <div class="metric-label">
                Optimization Candidates
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown(
    "<br>",
    unsafe_allow_html=True
)


# ============================================================
# ROUTE SELECTION
# ============================================================

left_control, right_control = st.columns(
    [2, 1]
)


with left_control:

    route_options = (
        ai_data[
            [
                "route_id",
                "route_long_name"
            ]
        ]
        .drop_duplicates()
        .sort_values("route_id")
    )

    route_labels = {

        row["route_id"]:
        f"{row['route_id']} — "
        f"{row['route_long_name']}"

        for _, row
        in route_options.iterrows()
    }

    selected_route_id = st.selectbox(
        "Select Route",
        options=route_options[
            "route_id"
        ].tolist(),
        format_func=lambda x:
        route_labels.get(x, x)
    )


with right_control:

    show_all_routes = st.checkbox(
        "Show all GTFS routes",
        value=False
    )


# ============================================================
# SELECTED ROUTE
# ============================================================

selected_row = ai_data[
    ai_data["route_id"]
    == str(selected_route_id)
]


if selected_row.empty:

    st.error(
        "Selected route was not found."
    )

    st.stop()


selected_row = selected_row.iloc[0]

selected_coordinates = (
    selected_row["map_coordinates"]
)


# ============================================================
# MAP CENTER
# ============================================================

if len(selected_coordinates) > 0:

    center_lat = (
        selected_coordinates[0][0]
    )

    center_lon = (
        selected_coordinates[0][1]
    )

else:

    center_lat = 28.6139
    center_lon = 77.2090


# ============================================================
# CREATE MAP
# ============================================================

m = folium.Map(
    location=[
        center_lat,
        center_lon
    ],
    zoom_start=11,
    tiles=None,
    control_scale=True
)


# ============================================================
# BASE MAP LAYERS
# ============================================================

folium.TileLayer(
    tiles="OpenStreetMap",
    name="Standard",
    control=True
).add_to(m)


folium.TileLayer(
    tiles=(
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "World_Imagery/MapServer/"
        "tile/{z}/{y}/{x}"
    ),
    attr="Esri World Imagery",
    name="Satellite",
    control=True
).add_to(m)


folium.TileLayer(
    tiles=(
        "https://{s}.basemaps.cartocdn.com/"
        "dark_all/{z}/{x}/{y}{r}.png"
    ),
    attr="CARTO",
    name="Dark",
    control=True
).add_to(m)


# ============================================================
# ROUTE LAYERS
# ============================================================

all_routes_layer = folium.FeatureGroup(
    name="All GTFS Routes",
    show=show_all_routes
)


candidate_layer = folium.FeatureGroup(
    name="Optimization Candidates",
    show=True
)


high_priority_layer = folium.FeatureGroup(
    name="High-Priority Review Routes",
    show=True
)


selected_layer = folium.FeatureGroup(
    name="Selected Route",
    show=True
)


simulated_vehicle_layer = folium.FeatureGroup(
    name="Simulated Vehicles",
    show=True
)


# ============================================================
# SIMULATED VEHICLE POSITIONS
# ============================================================

# IMPORTANT:
# These are simulated demonstration positions.
# They are NOT live GPS positions.

vehicle_routes = ai_data[
    ai_data["map_coordinates"]
    .apply(len)
    .ge(2)
].copy()


# Prefer high-priority routes
priority_vehicle_routes = vehicle_routes[
    vehicle_routes["optimization_status"]
    == "High-Priority Review"
]


if len(priority_vehicle_routes) >= 5:

    vehicle_routes = (
        priority_vehicle_routes
        .head(5)
    )

else:

    vehicle_routes = (
        vehicle_routes
        .head(5)
    )


for vehicle_number, (_, row) in enumerate(
    vehicle_routes.iterrows(),
    start=1
):

    coords = row["map_coordinates"]

    if len(coords) < 2:
        continue


    # Select a position along the representative route
    position_index = min(
        len(coords) // 2,
        len(coords) - 1
    )

    vehicle_position = (
        coords[position_index]
    )


    vehicle_popup = f"""
    <b>SIMULATED VEHICLE</b><br><br>

    Vehicle ID:
    SIM-{vehicle_number:02d}

    <br><br>

    Route:
    {row['route_id']}

    <br><br>

    Route Name:
    {row['route_long_name']}

    <br><br>

    Position Status:
    Simulated Position

    <br><br>

    AI Classification:
    {row['predicted_performance_class']}

    <br><br>

    Optimization Status:
    {row['optimization_status']}
    """


    folium.Marker(

        location=vehicle_position,

        popup=folium.Popup(
            vehicle_popup,
            max_width=340
        ),

        tooltip=(
            f"SIM-{vehicle_number:02d} | "
            "Simulated Vehicle"
        ),

        icon=folium.DivIcon(

            html="""
            <div style="
                width:18px;
                height:18px;
                border-radius:50%;
                background:#111827;
                border:3px solid white;
                box-shadow:
                    0 0 0 3px #2563eb;
            ">
            </div>
            """

        )
    ).add_to(
        simulated_vehicle_layer
    )


# ============================================================
# ADD ALL ROUTES
# ============================================================

if show_all_routes:

    for _, row in ai_data.iterrows():

        coords = row[
            "map_coordinates"
        ]

        if len(coords) < 2:
            continue

        folium.PolyLine(

            locations=coords,

            color="#64748b",

            weight=1,

            opacity=0.35,

            popup=folium.Popup(

                f"""
                <b>Route {row['route_id']}</b>
                <br>
                {row['route_long_name']}
                <br><br>
                Scheduled Intensity:
                {row['predicted_performance_class']}
                """,

                max_width=300

            )

        ).add_to(
            all_routes_layer
        )


# ============================================================
# OPTIMIZATION CANDIDATES
# ============================================================

candidate_rows = ai_data[
    ai_data["optimization_status"]
    == "Optimization Candidate"
]


for _, row in candidate_rows.iterrows():

    coords = row[
        "map_coordinates"
    ]

    if len(coords) < 2:
        continue


    folium.PolyLine(

        locations=coords,

        color="#f59e0b",

        weight=3,

        opacity=0.75,

        popup=folium.Popup(

            f"""
            <b>Optimization Candidate</b>

            <br><br>

            Route:
            {row['route_id']}

            <br>

            Name:
            {row['route_long_name']}

            <br><br>

            Scheduled Intensity:
            {row['predicted_performance_class']}
            """,

            max_width=320

        )

    ).add_to(
        candidate_layer
    )


# ============================================================
# HIGH-PRIORITY ROUTES
# ============================================================

priority_rows = ai_data[
    ai_data["optimization_status"]
    == "High-Priority Review"
]


for _, row in priority_rows.iterrows():

    coords = row[
        "map_coordinates"
    ]

    if len(coords) < 2:
        continue


    folium.PolyLine(

        locations=coords,

        color="#dc2626",

        weight=5,

        opacity=0.90,

        popup=folium.Popup(

            f"""
            <b>High-Priority Review</b>

            <br><br>

            Route:
            {row['route_id']}

            <br>

            Name:
            {row['route_long_name']}

            <br><br>

            Scheduled Intensity:
            {row['predicted_performance_class']}

            <br><br>

            Optimization Status:
            High-Priority Review
            """,

            max_width=340

        )

    ).add_to(
        high_priority_layer
    )


# ============================================================
# SELECTED ROUTE
# ============================================================

if len(selected_coordinates) >= 2:

    folium.PolyLine(

        locations=selected_coordinates,

        color="#2563eb",

        weight=7,

        opacity=1.0,

        popup=folium.Popup(

            f"""
            <b>Selected Route</b>

            <br><br>

            Route ID:
            {selected_row['route_id']}

            <br>

            Route Name:
            {selected_row['route_long_name']}

            <br><br>

            Scheduled Intensity:
            {selected_row['predicted_performance_class']}
            """,

            max_width=350

        )

    ).add_to(
        selected_layer
    )


    # Route start

    folium.CircleMarker(

        location=selected_coordinates[0],

        radius=7,

        color="#2563eb",

        fill=True,

        fill_opacity=1,

        popup="Route Start"

    ).add_to(
        selected_layer
    )


    # Route end

    folium.CircleMarker(

        location=selected_coordinates[-1],

        radius=7,

        color="#111827",

        fill=True,

        fill_opacity=1,

        popup="Route End"

    ).add_to(
        selected_layer
    )


# ============================================================
# ADD MAP LAYERS
# ============================================================

all_routes_layer.add_to(m)

candidate_layer.add_to(m)

high_priority_layer.add_to(m)

selected_layer.add_to(m)

simulated_vehicle_layer.add_to(m)


# ============================================================
# LAYER CONTROL
# ============================================================

folium.LayerControl(
    collapsed=False
).add_to(m)


# ============================================================
# FIT SELECTED ROUTE
# ============================================================

if len(selected_coordinates) >= 2:

    lats = [
        point[0]
        for point
        in selected_coordinates
    ]

    lons = [
        point[1]
        for point
        in selected_coordinates
    ]

    m.fit_bounds(
        [
            [
                min(lats),
                min(lons)
            ],

            [
                max(lats),
                max(lons)
            ]
        ]
    )


# ============================================================
# MAP + INSPECTOR
# ============================================================

map_col, inspector_col = st.columns(
    [7, 3],
    gap="large"
)


with map_col:

    st.markdown(
        "### Interactive Route Map"
    )

    st_folium(
        m,
        width=None,
        height=650,
        returned_objects=[]
    )


with inspector_col:

    st.markdown(
        "### Route Intelligence"
    )


    # --------------------------------------------------------
    # BASIC ROUTE INFORMATION
    # --------------------------------------------------------

    st.markdown(

        f"""
        <div class="info-card">

        <b>Route ID</b><br>
        {selected_row['route_id']}

        <br><br>

        <b>Route Name</b><br>
        {selected_row['route_long_name']}

        <br><br>

        <b>Stops in Representative Geometry</b><br>
        {int(selected_row['stop_count'])}

        </div>
        """,

        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # AI INTELLIGENCE
    # --------------------------------------------------------

    st.markdown(

        f"""
        <div class="info-card">

        <b>AI Classification</b><br>
        {selected_row['predicted_performance_class']}

        <br><br>

        <b>Trip Frequency</b><br>
        {int(selected_row['trip_frequency'])}

        <br><br>

        <b>Scheduled Stop Activity</b><br>
        {int(selected_row['total_stop_activity']):,}

        <br><br>

        <b>Average Hourly Activity</b><br>
        {selected_row['avg_hourly_activity']:.2f}

        <br><br>

        <b>Peak Hour</b><br>
        {int(selected_row['peak_hour'])}:00

        </div>
        """,

        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # OPTIMIZATION STATUS
    # --------------------------------------------------------

    status = selected_row[
        "optimization_status"
    ]


    st.markdown(

        f"""
        <div class="info-card">

        <b>Optimization Status</b><br>
        {status}

        </div>
        """,

        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # SIMULATION INFORMATION
    # --------------------------------------------------------

    st.markdown(

        """
        <div class="info-card">

        <b>Vehicle Layer</b><br>

        Simulated demonstration positions

        <div class="simulated-badge">
        SIMULATED — NOT LIVE GPS
        </div>

        </div>
        """,

        unsafe_allow_html=True
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.markdown(

    """
    <div class="disclaimer">

    <b>Data interpretation:</b>

    RouteRanker uses GTFS-derived scheduled
    stop-time activity and machine-learning
    outputs.

    These values do not represent passenger
    ridership, live passenger demand,
    vehicle capacity, or actual traffic
    conditions.

    <br><br>

    <b>Optimization interpretation:</b>

    High-priority routes are candidates for
    operational review based on route similarity
    and scheduled-service characteristics.

    They should be reviewed for potential
    consolidation or other service optimization.

    The system does not automatically recommend
    merging routes.

    <br><br>

    <b>Vehicle simulation:</b>

    Vehicle markers shown on this map are
    simulated demonstration positions and
    are not live vehicle GPS data.

    </div>
    """,

    unsafe_allow_html=True
)