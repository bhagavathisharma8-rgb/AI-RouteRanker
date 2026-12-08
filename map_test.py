import streamlit as st
import pandas as pd
import pydeck as pdk

st.set_page_config(
    page_title="AI-RouteRanker Map",
    layout="wide"
)

st.title("AI-RouteRanker Transit Map")

st.write(
    "Interactive visualization of GTFS transit stop locations."
)

# --------------------------------------------------
# Load GTFS stops
# --------------------------------------------------

stops_path = "data/stops.txt"

stops = pd.read_csv(stops_path)

# Convert coordinates to numeric values
stops["stop_lat"] = pd.to_numeric(
    stops["stop_lat"],
    errors="coerce"
)

stops["stop_lon"] = pd.to_numeric(
    stops["stop_lon"],
    errors="coerce"
)

# Remove rows without valid coordinates
stops = stops.dropna(
    subset=["stop_lat", "stop_lon"]
)

# --------------------------------------------------
# Basic information
# --------------------------------------------------

st.metric(
    "Mapped Stops",
    f"{len(stops):,}"
)

# Calculate map center
center_lat = stops["stop_lat"].mean()
center_lon = stops["stop_lon"].mean()

# --------------------------------------------------
# Create map layer
# --------------------------------------------------

stop_layer = pdk.Layer(
    "ScatterplotLayer",
    data=stops,
    get_position="[stop_lon, stop_lat]",
    get_radius=35,
    get_fill_color="[40, 120, 255, 180]",
    pickable=True,
    auto_highlight=True
)

# --------------------------------------------------
# Map camera
# --------------------------------------------------

view_state = pdk.ViewState(
    latitude=center_lat,
    longitude=center_lon,
    zoom=10,
    pitch=0
)

# --------------------------------------------------
# Create interactive map
# --------------------------------------------------

deck = pdk.Deck(
    layers=[stop_layer],
    initial_view_state=view_state,

    tooltip={
        "html": """
        <b>Stop:</b> {stop_name}<br/>
        <b>Stop ID:</b> {stop_id}<br/>
        <b>Latitude:</b> {stop_lat}<br/>
        <b>Longitude:</b> {stop_lon}
        """,
        "style": {
            "backgroundColor": "white",
            "color": "black"
        }
    }
)

st.pydeck_chart(
    deck,
    use_container_width=True
)