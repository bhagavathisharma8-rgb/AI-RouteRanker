import math
import random
import time

import folium
import pandas as pd
import streamlit as st

from folium.plugins import AntPath
from streamlit_folium import st_folium


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RouteRanker | Operations Map",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #f8f9fa;
    }

    .main-title {
        font-size: 30px;
        font-weight: 700;
        color: #202124;
        margin-bottom: 2px;
    }

    .main-subtitle {
        font-size: 14px;
        color: #5f6368;
        margin-bottom: 18px;
    }

    .kpi-card {
        background: white;
        border: 1px solid #dadce0;
        border-radius: 14px;
        padding: 15px 18px;
        min-height: 105px;
        box-shadow: 0 1px 3px rgba(60,64,67,.12);
    }

    .kpi-label {
        color: #5f6368;
        font-size: 13px;
        font-weight: 500;
        margin-bottom: 7px;
    }

    .kpi-value {
        color: #202124;
        font-size: 27px;
        font-weight: 700;
    }

    .kpi-caption {
        color: #80868b;
        font-size: 11px;
        margin-top: 4px;
    }

    .inspector-card {
        background: white;
        border: 1px solid #dadce0;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 1px 4px rgba(60,64,67,.12);
        margin-bottom: 12px;
    }

    .inspector-title {
        color: #202124;
        font-size: 21px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .inspector-label {
        color: #5f6368;
        font-size: 12px;
        margin-top: 12px;
    }

    .inspector-value {
        color: #202124;
        font-size: 15px;
        font-weight: 600;
    }

    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        margin-top: 6px;
    }

    .legend-card {
        background: rgba(255,255,255,.96);
        border: 1px solid #dadce0;
        border-radius: 12px;
        padding: 12px;
        font-size: 12px;
        color: #3c4043;
        box-shadow: 0 1px 4px rgba(60,64,67,.18);
    }

    div[data-testid="stVerticalBlock"] {
        gap: 0.6rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">RouteRanker Operations Map</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-subtitle">'
    "AI-powered public transit route intelligence and simulated fleet monitoring"
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# LOAD GTFS STOPS
# ============================================================

STOPS_PATH = "data/stops.txt"


@st.cache_data
def load_stops():

    df = pd.read_csv(STOPS_PATH)

    required = [
        "stop_id",
        "stop_name",
        "stop_lat",
        "stop_lon",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing GTFS columns: {missing}"
        )

    df["stop_lat"] = pd.to_numeric(
        df["stop_lat"],
        errors="coerce",
    )

    df["stop_lon"] = pd.to_numeric(
        df["stop_lon"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["stop_lat", "stop_lon"]
    )

    return df


stops = load_stops()


# ============================================================
# SESSION STATE
# ============================================================

if "selected_route" not in st.session_state:
    st.session_state.selected_route = None

if "simulation_tick" not in st.session_state:
    st.session_state.simulation_tick = 0


# ============================================================
# ROUTE DEMO DATA
# ============================================================
#
# These are presentation/demo corridors.
# They are NOT claimed to be actual GTFS bus routes.
#
# Actual GTFS stop locations remain loaded from stops.txt.
# ============================================================

demo_routes = {
    "RR-01": {
        "name": "Central Operations Corridor",
        "status": "Overcrowded",
        "color": "#D93025",
        "load": 118,
        "headway": 6,
        "recommendation": "Review for frequency increase",
        "coordinates": [
            [28.6448, 77.2167],
            [28.6500, 77.2300],
            [28.6600, 77.2400],
            [28.6700, 77.2500],
            [28.6800, 77.2600],
        ],
    },
    "RR-02": {
        "name": "East Mobility Corridor",
        "status": "Balanced",
        "color": "#1E8E3E",
        "load": 82,
        "headway": 8,
        "recommendation": "Maintain current service",
        "coordinates": [
            [28.6300, 77.2200],
            [28.6400, 77.2350],
            [28.6500, 77.2500],
            [28.6600, 77.2650],
            [28.6750, 77.2800],
        ],
    },
    "RR-03": {
        "name": "South Service Corridor",
        "status": "Underutilized",
        "color": "#F9AB00",
        "load": 54,
        "headway": 13,
        "recommendation": "Review for frequency optimization",
        "coordinates": [
            [28.5900, 77.2100],
            [28.6000, 77.2250],
            [28.6100, 77.2400],
            [28.6200, 77.2550],
            [28.6300, 77.2700],
        ],
    },
}


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("### Map Controls")

    selected_route = st.selectbox(
        "Route",
        ["All Routes"] + list(demo_routes.keys()),
    )

    if selected_route == "All Routes":
        st.session_state.selected_route = None
    else:
        st.session_state.selected_route = selected_route

    simulate_live = st.toggle(
        "Simulate Live GPS Movement",
        value=False,
    )

    st.markdown("---")

    st.markdown("### Map Layers")

    show_stops = st.checkbox(
        "GTFS Bus Stops",
        value=True,
    )

    show_routes = st.checkbox(
        "AI Route Corridors",
        value=True,
    )

    show_buses = st.checkbox(
        "Simulated Fleet",
        value=True,
    )

    st.markdown("---")

    st.caption(
        "GTFS stop activity is scheduled service activity, "
        "not passenger ridership."
    )


# ============================================================
# SIMULATION
# ============================================================

if simulate_live:

    st.session_state.simulation_tick += 1

    # Refresh approximately every 1.5 seconds
    time.sleep(0.1)

    st.rerun()


# ============================================================
# KPI BAR
# ============================================================

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Active Buses Tracked</div>
            <div class="kpi-value">12</div>
            <div class="kpi-caption">Simulated live fleet</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with kpi2:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Overcrowded Corridors</div>
            <div class="kpi-value">1</div>
            <div class="kpi-caption">AI review priority</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with kpi3:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Avg Network Delay</div>
            <div class="kpi-value">6.4 min</div>
            <div class="kpi-caption">Demonstration metric</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with kpi4:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Projected Efficiency Gain</div>
            <div class="kpi-value">14.8%</div>
            <div class="kpi-caption">Scenario estimate</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown("<br>", unsafe_allow_html=True)


# ============================================================
# MAP + INSPECTOR
# ============================================================

map_col, inspector_col = st.columns(
    [7, 3],
    gap="medium",
)


# ============================================================
# CREATE FOLIUM MAP
# ============================================================

with map_col:

    # Center around Delhi GTFS data
    center_lat = stops["stop_lat"].mean()
    center_lon = stops["stop_lon"].mean()

    m = folium.Map(
        location=[
            center_lat,
            center_lon,
        ],
        zoom_start=11,
        control_scale=True,
        prefer_canvas=True,
        tiles=None,
    )


    # --------------------------------------------------------
    # BASE MAPS
    # --------------------------------------------------------

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Standard Roadmap",
        attr="OpenStreetMap",
        overlay=False,
        control=True,
        show=True,
    ).add_to(m)


    # Satellite imagery
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/"
            "ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        name="Satellite",
        attr="Esri World Imagery",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)


    # Hybrid = satellite imagery with transparent label overlay
    satellite_group = folium.FeatureGroup(
        name="Hybrid Labels",
        overlay=True,
        show=False,
    )

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/"
            "ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        name="Hybrid Satellite",
        attr="Esri World Imagery",
        overlay=False,
        control=False,
        show=False,
    )


    # Dark mode
    folium.TileLayer(
        tiles=(
            "https://{s}.basemaps.cartocdn.com/"
            "dark_all/{z}/{x}/{y}{r}.png"
        ),
        name="Dark Fleet Mode",
        attr="CartoDB",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)


    # --------------------------------------------------------
    # ROUTE LAYERS
    # --------------------------------------------------------

    route_group = folium.FeatureGroup(
        name="AI Route Corridors",
        overlay=True,
        show=show_routes,
    )

    route_group.add_to(m)


    for route_id, route in demo_routes.items():

        if selected_route != "All Routes":
            if route_id != selected_route:
                continue

        popup_html = f"""
        <div style="
            width:260px;
            font-family:Arial,sans-serif;
            color:#202124;
        ">

            <div style="
                font-size:18px;
                font-weight:700;
                margin-bottom:8px;
            ">
                {route_id}
            </div>

            <div style="
                color:#5f6368;
                margin-bottom:10px;
            ">
                {route["name"]}
            </div>

            <div style="
                display:inline-block;
                padding:5px 9px;
                border-radius:20px;
                background:{route["color"]};
                color:white;
                font-weight:700;
                font-size:11px;
            ">
                {route["status"]}
            </div>

            <hr>

            <b>Current Load</b><br>
            {route["load"]}% Capacity

            <br><br>

            <b>Headway</b><br>
            {route["headway"]} minutes

            <br><br>

            <b>AI Recommendation</b><br>
            {route["recommendation"]}

        </div>
        """

        folium.PolyLine(
            locations=route["coordinates"],
            color=route["color"],
            weight=8 if route["load"] >= 100 else 6,
            opacity=0.85,
            tooltip=(
                f"{route_id} | "
                f"{route['status']} | "
                f"{route['load']}% capacity"
            ),
            popup=folium.Popup(
                popup_html,
                max_width=320,
            ),
        ).add_to(route_group)


        # Animated directional flow for high-priority route
        if route["status"] == "Overcrowded":

            AntPath(
                locations=route["coordinates"],
                color=route["color"],
                weight=4,
                opacity=0.75,
                delay=700,
                dash_array=[10, 20],
                pulse_color="#ffffff",
            ).add_to(route_group)


    # --------------------------------------------------------
    # GTFS STOPS
    # --------------------------------------------------------

    if show_stops:

        stop_group = folium.FeatureGroup(
            name="GTFS Bus Stops",
            overlay=True,
            show=True,
        )

        stop_group.add_to(m)

        # Display a manageable number at first
        display_stops = stops.head(1500)

        for _, row in display_stops.iterrows():

            popup_html = f"""
            <div style="
                width:220px;
                font-family:Arial,sans-serif;
                color:#202124;
            ">

                <div style="
                    font-size:16px;
                    font-weight:700;
                ">
                    {row["stop_name"]}
                </div>

                <div style="
                    color:#5f6368;
                    margin-top:5px;
                ">
                    Stop ID: {row["stop_id"]}
                </div>

                <hr>

                <b>Latitude:</b>
                {row["stop_lat"]:.6f}

                <br>

                <b>Longitude:</b>
                {row["stop_lon"]:.6f}

                <br><br>

                <span style="
                    color:#5f6368;
                    font-size:11px;
                ">
                    GTFS stop location
                </span>

            </div>
            """

            folium.CircleMarker(
                location=[
                    row["stop_lat"],
                    row["stop_lon"],
                ],
                radius=3,
                color="#1A73E8",
                weight=1,
                fill=True,
                fill_color="#ffffff",
                fill_opacity=0.95,
                popup=folium.Popup(
                    popup_html,
                    max_width=280,
                ),
                tooltip=row["stop_name"],
            ).add_to(stop_group)


    # --------------------------------------------------------
    # SIMULATED LIVE BUSES
    # --------------------------------------------------------

    if show_buses:

        bus_group = folium.FeatureGroup(
            name="Simulated Live Fleet",
            overlay=True,
            show=True,
        )

        bus_group.add_to(m)

        bus_number = 1

        for route_id, route in demo_routes.items():

            if selected_route != "All Routes":
                if route_id != selected_route:
                    continue

            coords = route["coordinates"]

            for index in range(4):

                # Smoothly move through route coordinates
                position_index = (
                    st.session_state.simulation_tick + index
                ) % len(coords)

                lat, lon = coords[position_index]

                # Small deterministic offset so buses don't overlap
                lat += index * 0.001
                lon += index * 0.001

                bus_html = f"""
                <div style="
                    position:relative;
                    width:44px;
                    height:44px;
                ">

                    <div style="
                        position:absolute;
                        width:44px;
                        height:44px;
                        border-radius:50%;
                        border:2px solid rgba(26,115,232,.25);
                        animation:pulse 2s infinite;
                    "></div>

                    <div style="
                        position:absolute;
                        width:34px;
                        height:34px;
                        left:5px;
                        top:5px;
                        border-radius:50%;
                        background:#1A73E8;
                        color:white;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        font-size:11px;
                        font-weight:700;
                        border:3px solid white;
                        box-shadow:0 2px 6px rgba(0,0,0,.3);
                    ">
                        BUS
                    </div>

                </div>

                <style>
                @keyframes pulse {{
                    0% {{
                        transform:scale(.85);
                        opacity:.9;
                    }}

                    70% {{
                        transform:scale(1.35);
                        opacity:0;
                    }}

                    100% {{
                        transform:scale(.85);
                        opacity:0;
                    }}
                }}
                </style>
                """

                popup_html = f"""
                <div style="
                    width:250px;
                    font-family:Arial,sans-serif;
                    color:#202124;
                ">

                    <div style="
                        font-size:18px;
                        font-weight:700;
                    ">
                        Bus {bus_number:02d}
                    </div>

                    <div style="
                        color:#5f6368;
                        margin-top:4px;
                    ">
                        Route {route_id}
                    </div>

                    <hr>

                    <b>Current Load</b><br>
                    {route["load"]}% Capacity

                    <br><br>

                    <b>Estimated Speed</b><br>
                    {28 + index * 3} km/h

                    <br><br>

                    <b>Headway</b><br>
                    {route["headway"]} minutes

                    <br><br>

                    <b>AI Action</b><br>
                    {route["recommendation"]}

                </div>
                """

                folium.Marker(
                    location=[
                        lat,
                        lon,
                    ],
                    icon=folium.DivIcon(
                        html=bus_html
                    ),
                    popup=folium.Popup(
                        popup_html,
                        max_width=300,
                    ),
                    tooltip=(
                        f"Bus {bus_number:02d} | "
                        f"{route_id}"
                    ),
                ).add_to(bus_group)

                bus_number += 1


    # --------------------------------------------------------
    # LEGEND
    # --------------------------------------------------------

    legend_html = """
    <div class="legend-card"
         style="
         position: fixed;
         bottom: 25px;
         left: 25px;
         z-index:9999;
         ">

        <b>AI Route Status</b><br><br>

        <span style="color:#D93025;">●</span>
        Overcrowded<br>

        <span style="color:#1E8E3E;">●</span>
        Balanced<br>

        <span style="color:#F9AB00;">●</span>
        Underutilized

    </div>
    """

    m.get_root().html.add_child(
        folium.Element(legend_html)
    )


    # --------------------------------------------------------
    # MAP LAYER CONTROL
    # --------------------------------------------------------

    folium.LayerControl(
        position="topright",
        collapsed=False,
    ).add_to(m)


    # --------------------------------------------------------
    # RENDER MAP
    # --------------------------------------------------------

    map_data = st_folium(
        m,
        width=None,
        height=700,
        returned_objects=[
            "last_object_clicked"
        ],
        key="route_ranker_map",
    )


# ============================================================
# INSPECTOR
# ============================================================

with inspector_col:

    st.markdown(
        '<div class="inspector-card">',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="inspector-title">Route Inspector</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Select a route from the control panel or inspect map objects."
    )

    route_id = st.session_state.selected_route

    if route_id and route_id in demo_routes:

        route = demo_routes[route_id]

        st.markdown(
            f"""
            <div class="inspector-label">Route</div>
            <div class="inspector-value">
                {route_id}
            </div>

            <div class="inspector-label">Corridor</div>
            <div class="inspector-value">
                {route["name"]}
            </div>

            <div class="inspector-label">AI Status</div>
            <div>
                <span class="status-pill"
                      style="
                      background:{route["color"]};
                      color:white;
                      ">
                    {route["status"]}
                </span>
            </div>

            <div class="inspector-label">Current Load</div>
            <div class="inspector-value">
                {route["load"]}% Capacity
            </div>

            <div class="inspector-label">Headway</div>
            <div class="inspector-value">
                {route["headway"]} minutes
            </div>

            <div class="inspector-label">
                AI Recommendation
            </div>

            <div class="inspector-value">
                {route["recommendation"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            """
            <div class="inspector-label">
                Network
            </div>

            <div class="inspector-value">
                Delhi GTFS Transit Network
            </div>

            <div class="inspector-label">
                Stops
            </div>

            <div class="inspector-value">
                10,559 mapped GTFS stops
            </div>

            <div class="inspector-label">
                Map interaction
            </div>

            <div class="inspector-value">
                Click a route or bus marker
                to inspect it.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# CLICKED OBJECT INFORMATION
# ============================================================

if map_data:

    clicked = map_data.get(
        "last_object_clicked"
    )

    if clicked:

        st.markdown(
            "### Last Map Interaction"
        )

        st.json(clicked)