import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium

st.set_page_config(
    page_title="AI-RouteRanker | Real GTFS Map",
    page_icon=None,
    layout="wide"
)

st.title("AI-RouteRanker — Real GTFS Route Map")

DATA_PATH = "data"

# --------------------------------------------------
# Load route geometry
# --------------------------------------------------

@st.cache_data
def load_route_geometry():
    return pd.read_csv(
        f"{DATA_PATH}/route_geometry.csv"
    )


route_geometry = load_route_geometry()

st.success(
    f"Loaded {len(route_geometry):,} real GTFS routes"
)

# --------------------------------------------------
# Route selector
# --------------------------------------------------

route_options = route_geometry[
    [
        "route_id",
        "route_long_name"
    ]
].copy()

route_options["display"] = (
    route_options["route_id"].astype(str)
    + " — "
    + route_options["route_long_name"].fillna("")
)

selected_display = st.selectbox(
    "Select a route",
    route_options["display"].tolist()
)

selected_row = route_options[
    route_options["display"] == selected_display
].iloc[0]

selected_route_id = selected_row["route_id"]

route = route_geometry[
    route_geometry["route_id"] == selected_route_id
].iloc[0]

# --------------------------------------------------
# Convert coordinate string
# --------------------------------------------------

coordinates = []

for point in str(route["coordinates"]).split("|"):

    lat, lon = point.split(",")

    coordinates.append(
        [float(lat), float(lon)]
    )

# --------------------------------------------------
# Map center
# --------------------------------------------------

center_lat = sum(
    point[0] for point in coordinates
) / len(coordinates)

center_lon = sum(
    point[1] for point in coordinates
) / len(coordinates)

# --------------------------------------------------
# Create map
# --------------------------------------------------

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=11,
    control_scale=True,
    tiles="OpenStreetMap"
)

# --------------------------------------------------
# Route line
# --------------------------------------------------

folium.PolyLine(
    locations=coordinates,
    color="#2563eb",
    weight=6,
    opacity=0.85,
    tooltip=(
        f"Route {route['route_id']} — "
        f"{route['route_long_name']}"
    )
).add_to(m)

# --------------------------------------------------
# Stop points
# --------------------------------------------------

for index, point in enumerate(coordinates):

    folium.CircleMarker(
        location=point,
        radius=3,
        color="#ffffff",
        weight=1,
        fill=True,
        fill_color="#2563eb",
        fill_opacity=0.9,
        tooltip=f"Stop {index + 1}"
    ).add_to(m)

# --------------------------------------------------
# Route information
# --------------------------------------------------

st.subheader("Selected Route")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Route ID",
        str(route["route_id"])
    )

with col2:
    st.metric(
        "Stops",
        int(route["stop_count"])
    )

with col3:
    st.metric(
        "Route Name",
        str(route["route_long_name"])
    )

# --------------------------------------------------
# Display map
# --------------------------------------------------

st_folium(
    m,
    width=None,
    height=650
)