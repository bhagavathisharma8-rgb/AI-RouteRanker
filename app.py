from pathlib import Path
import ast
import math

import numpy as np
import pandas as pd
import streamlit as st
import folium

from streamlit_folium import st_folium
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RouteRanker | AI-Powered Transit Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ASSETS_DIR = APP_DIR / "assets"


# ============================================================
# SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state["page"] = "Home"

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "username" not in st.session_state:
    st.session_state["username"] = ""

if "route_from" not in st.session_state:
    st.session_state["route_from"] = ""

if "route_to" not in st.session_state:
    st.session_state["route_to"] = ""

if "selected_route" not in st.session_state:
    st.session_state["selected_route"] = "All GTFS Routes"

if "map_style" not in st.session_state:
    st.session_state["map_style"] = "Map"


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(filename):
    path = DATA_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            path,
            low_memory=False,
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_gtfs(filename):
    path = DATA_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            path,
            low_memory=False,
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_gtfs_small(filename, usecols=None, dtype=None):
    path = DATA_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            path,
            usecols=usecols,
            dtype=dtype,
            low_memory=False,
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_optimization_file():

    exact_candidates = [
        "high_priority_route_review.csv",
        "high_priority_route_reviews.csv",
        "final_route_optimization_recommendations.csv",
        "enriched_route_optimization_recommendations.csv",
    ]

    for filename in exact_candidates:

        path = DATA_DIR / filename

        if path.exists():

            try:

                df = pd.read_csv(
                    path,
                    low_memory=False,
                )

                if not df.empty:
                    return df

            except Exception:
                pass

    csv_files = list(DATA_DIR.glob("*.csv"))

    for path in csv_files:

        name = path.name.lower()

        if (
            "optimization" in name
            or "high_priority" in name
            or "route_review" in name
        ):

            try:

                df = pd.read_csv(
                    path,
                    low_memory=False,
                )

                if not df.empty:
                    return df

            except Exception:
                pass

    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_route_geometry():

    path = DATA_DIR / "route_geometry.csv"

    if not path.exists():
        return pd.DataFrame()

    try:

        return pd.read_csv(
            path,
            low_memory=False,
        )

    except Exception:

        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_stop_connectivity():

    path = DATA_DIR / "stop_connectivity.csv"

    if not path.exists():
        return pd.DataFrame()

    try:

        df = pd.read_csv(
            path,
            low_memory=False,
        )

        required = [
            "stop_id",
            "route_count",
            "stop_lat",
            "stop_lon",
            "stop_name",
        ]

        if not all(
            column in df.columns
            for column in required
        ):
            return pd.DataFrame()

        df["route_count"] = pd.to_numeric(
            df["route_count"],
            errors="coerce",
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
            subset=[
                "route_count",
                "stop_lat",
                "stop_lon",
            ]
        )

        return df

    except Exception:

        return pd.DataFrame()


# ============================================================
# BASIC HELPERS
# ============================================================

def find_column(df, possible_names):

    if df.empty:
        return None

    normalized = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for name in possible_names:

        key = name.strip().lower()

        if key in normalized:
            return normalized[key]

    for col in df.columns:

        col_lower = str(col).lower()

        for name in possible_names:

            if name.lower() in col_lower:
                return col

    return None


def safe_number(value, default=0):

    try:

        if pd.isna(value):
            return default

        return float(value)

    except Exception:

        return default


def parse_coordinates(value):

    if value is None:
        return []

    if isinstance(value, float) and math.isnan(value):
        return []

    try:

        parsed = value

        if isinstance(value, str):
            parsed = ast.literal_eval(value)

        if not isinstance(parsed, (list, tuple)):
            return []

        coordinates = []

        for point in parsed:

            if (
                isinstance(point, (list, tuple))
                and len(point) >= 2
            ):

                lat = safe_number(
                    point[0],
                    None,
                )

                lon = safe_number(
                    point[1],
                    None,
                )

                if (
                    lat is not None
                    and lon is not None
                    and -90 <= lat <= 90
                    and -180 <= lon <= 180
                ):

                    coordinates.append(
                        (lat, lon)
                    )

        return coordinates

    except Exception:

        return []


def simplify_coordinates(
    coordinates,
    max_points=70,
):

    if not coordinates:
        return []

    if len(coordinates) <= max_points:
        return coordinates

    indexes = np.linspace(
        0,
        len(coordinates) - 1,
        max_points,
    ).round().astype(int)

    return [
        coordinates[int(index)]
        for index in indexes
    ]


# ============================================================
# ROUTE GEOMETRY INDEX
# ============================================================

@st.cache_data(
    show_spinner="Preparing route geometry..."
)
def load_route_geometry_index():

    geometry_df = load_route_geometry()

    if geometry_df.empty:
        return {}

    route_col = find_column(
        geometry_df,
        ["route_id"],
    )

    coordinates_col = find_column(
        geometry_df,
        ["coordinates"],
    )

    if not route_col or not coordinates_col:
        return {}

    result = {}

    for row in geometry_df.itertuples(
        index=False
    ):

        try:

            route_id = str(
                getattr(
                    row,
                    route_col,
                )
            )

            coordinate_value = getattr(
                row,
                coordinates_col,
            )

            coordinates = parse_coordinates(
                coordinate_value
            )

            if len(coordinates) >= 2:

                if route_id not in result:

                    result[route_id] = coordinates

        except Exception:

            continue

    return result


# ============================================================
# STOPS LOOKUP
# ============================================================

@st.cache_data(
    show_spinner=False
)
def load_stops_lookup():

    path = DATA_DIR / "stops.txt"

    if not path.exists():
        return pd.DataFrame()

    try:

        df = pd.read_csv(
            path,
            usecols=[
                "stop_id",
                "stop_name",
                "stop_lat",
                "stop_lon",
            ],
            dtype={
                "stop_id": str,
                "stop_name": str,
            },
            low_memory=False,
        )

        df["stop_lat"] = pd.to_numeric(
            df["stop_lat"],
            errors="coerce",
        )

        df["stop_lon"] = pd.to_numeric(
            df["stop_lon"],
            errors="coerce",
        )

        return df.dropna(
            subset=[
                "stop_lat",
                "stop_lon",
            ]
        )

    except Exception:

        return pd.DataFrame()


# ============================================================
# ROUTE-STOP INDEX
# ============================================================
#
# This is the important performance improvement.
#
# The old app repeatedly searched the complete
# 3.7M-row stop_times.txt file.
#
# This version creates:
#
# data/route_stop_index.csv
#
# only once.
#
# Future map loads use this small index instead.
# ============================================================

@st.cache_data(
    show_spinner="Preparing route-stop index (first time only)..."
)
def load_route_stop_index():

    cache_path = (
        DATA_DIR / "route_stop_index.csv"
    )

    # --------------------------------------------------------
    # Existing cache
    # --------------------------------------------------------

    if cache_path.exists():

        try:

            cached = pd.read_csv(
                cache_path,
                dtype=str,
                low_memory=False,
            )

            if {
                "route_id",
                "stop_id",
            }.issubset(
                cached.columns
            ):

                return (
                    cached[
                        [
                            "route_id",
                            "stop_id",
                        ]
                    ]
                    .dropna()
                    .drop_duplicates()
                )

        except Exception:

            pass

    # --------------------------------------------------------
    # Build from route geometry representative trips
    # --------------------------------------------------------

    geometry_df = load_route_geometry()

    if geometry_df.empty:
        return pd.DataFrame(
            columns=[
                "route_id",
                "stop_id",
            ]
        )

    geometry_route_col = find_column(
        geometry_df,
        ["route_id"],
    )

    geometry_trip_col = find_column(
        geometry_df,
        ["trip_id"],
    )

    if (
        not geometry_route_col
        or not geometry_trip_col
    ):

        return pd.DataFrame(
            columns=[
                "route_id",
                "stop_id",
            ]
        )

    representatives = (
        geometry_df[
            [
                geometry_route_col,
                geometry_trip_col,
            ]
        ]
        .dropna()
        .copy()
    )

    representatives[
        geometry_route_col
    ] = representatives[
        geometry_route_col
    ].astype(str)

    representatives[
        geometry_trip_col
    ] = representatives[
        geometry_trip_col
    ].astype(str)

    representatives = (
        representatives
        .drop_duplicates(
            subset=[geometry_route_col]
        )
    )

    trip_to_route = dict(
        zip(
            representatives[
                geometry_trip_col
            ],
            representatives[
                geometry_route_col
            ],
        )
    )

    trip_ids = set(
        representatives[
            geometry_trip_col
        ]
    )

    stop_times_path = (
        DATA_DIR / "stop_times.txt"
    )

    if (
        not stop_times_path.exists()
        or not trip_ids
    ):

        return pd.DataFrame(
            columns=[
                "route_id",
                "stop_id",
            ]
        )

    parts = []

    try:

        for chunk in pd.read_csv(
            stop_times_path,
            usecols=[
                "trip_id",
                "stop_id",
            ],
            dtype=str,
            chunksize=300000,
            low_memory=False,
        ):

            chunk["trip_id"] = (
                chunk["trip_id"]
                .astype(str)
            )

            filtered = chunk[
                chunk["trip_id"].isin(
                    trip_ids
                )
            ].copy()

            if filtered.empty:
                continue

            filtered[
                "route_id"
            ] = filtered[
                "trip_id"
            ].map(
                trip_to_route
            )

            filtered = filtered.dropna(
                subset=[
                    "route_id",
                    "stop_id",
                ]
            )

            parts.append(
                filtered[
                    [
                        "route_id",
                        "stop_id",
                    ]
                ]
            )

    except Exception:

        return pd.DataFrame(
            columns=[
                "route_id",
                "stop_id",
            ]
        )

    if not parts:

        return pd.DataFrame(
            columns=[
                "route_id",
                "stop_id",
            ]
        )

    result = (
        pd.concat(
            parts,
            ignore_index=True,
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )

    try:

        result.to_csv(
            cache_path,
            index=False,
        )

    except Exception:

        pass

    return result


# ============================================================
# SELECTED ROUTE STOP COORDINATES
# ============================================================

@st.cache_data(
    show_spinner=False
)
def get_route_stop_coordinates(
    route_id
):

    route_stop_index = (
        load_route_stop_index()
    )

    stops_lookup = (
        load_stops_lookup()
    )

    if (
        route_stop_index.empty
        or stops_lookup.empty
    ):

        return pd.DataFrame()

    selected = (
        route_stop_index[
            route_stop_index[
                "route_id"
            ].astype(str)
            == str(route_id)
        ]
        .copy()
    )

    if selected.empty:
        return pd.DataFrame()

    selected[
        "route_id"
    ] = selected[
        "route_id"
    ].astype(str)

    selected[
        "stop_id"
    ] = selected[
        "stop_id"
    ].astype(str)

    stops_lookup[
        "stop_id"
    ] = stops_lookup[
        "stop_id"
    ].astype(str)

    merged = selected.merge(
        stops_lookup,
        on="stop_id",
        how="left",
    )

    merged = merged.dropna(
        subset=[
            "stop_lat",
            "stop_lon",
        ]
    )

    return merged.drop_duplicates(
        subset=["stop_id"]
    )


# ============================================================
# FULL NETWORK GEOJSON
# ============================================================

@st.cache_data(
    show_spinner="Preparing full GTFS route map..."
)
def load_full_network_geojson():

    geometry = (
        load_route_geometry_index()
    )

    features = []

    for route_id, coordinates in geometry.items():

        simplified = (
            simplify_coordinates(
                coordinates,
                max_points=55,
            )
        )

        if len(simplified) < 2:
            continue

        line_coordinates = [
            [
                float(lon),
                float(lat),
            ]
            for lat, lon in simplified
        ]

        features.append(
            {
                "type": "Feature",
                "properties": {
                    "route_id": str(
                        route_id
                    )
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": line_coordinates,
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
    }


# ============================================================
# NETWORK INFORMATION
# ============================================================

routes_df = load_gtfs(
    "routes.txt"
)

stops_df = load_gtfs(
    "stops.txt"
)

route_profile = load_csv(
    "route_profile.csv"
)

if route_profile.empty:

    route_profile = load_csv(
        "route_profile_clustered.csv"
    )

classification_df = load_csv(
    "route_classification_inference.csv"
)

optimization_df = (
    load_optimization_file()
)

ai_map_df = load_csv(
    "ai_route_map_data.csv"
)

route_geometry_df = (
    load_route_geometry()
)

stop_connectivity_df = (
    load_stop_connectivity()
)


TOTAL_ROUTES = (
    len(routes_df)
    if not routes_df.empty
    else 2403
)

if TOTAL_ROUTES <= 0:
    TOTAL_ROUTES = 2403


NETWORK_CITY = "Delhi"


# ============================================================
# OPTIMIZATION COUNTS
# ============================================================

def calculate_optimization_candidates():

    if not ai_map_df.empty:

        status_col = find_column(
            ai_map_df,
            [
                "optimization_status"
            ],
        )

        if status_col:

            status = (
                ai_map_df[
                    status_col
                ]
                .astype(str)
            )

            mask = (
                status.str.contains(
                    "Optimization Candidate",
                    case=False,
                    na=False,
                )
                &
                ~status.str.contains(
                    "No Optimization Candidate",
                    case=False,
                    na=False,
                )
            )

            result = int(
                mask.sum()
            )

            if result > 0:
                return result

    return 74


OPTIMIZATION_CANDIDATES = (
    calculate_optimization_candidates()
)


HIGH_PRIORITY_REVIEWS = 15

if not optimization_df.empty:

    priority_col = find_column(
        optimization_df,
        [
            "priority",
            "review_priority",
            "optimization_priority",
        ],
    )

    if priority_col:

        values = (
            optimization_df[
                priority_col
            ]
            .astype(str)
            .str.lower()
        )

        detected = (
            values.str.contains(
                "high",
                na=False,
            ).sum()
        )

        if detected > 0:

            HIGH_PRIORITY_REVIEWS = int(
                detected
            )


# ============================================================
# NAVIGATION
# ============================================================

def go_to(page_name):

    st.session_state[
        "page"
    ] = page_name

    st.rerun()


def show_navigation():

    st.write("")

    left, middle, right = st.columns(
        [1.3, 4.2, 1.5]
    )

    with left:

        if st.button(
            "RouteRanker",
            key="brand_home",
        ):

            go_to("Home")

    with middle:

        pages = [
            ("Home", "Home"),
            ("Route Map", "Route Map"),
            (
                "Route Analysis",
                "Route Analysis",
            ),
            (
                "Optimization",
                "Optimization",
            ),
            (
                "Model Performance",
                "Model Performance",
            ),
        ]

        nav_cols = st.columns(
            len(pages)
        )

        for col, (
            label,
            page,
        ) in zip(
            nav_cols,
            pages,
        ):

            with col:

                if st.button(
                    label,
                    key=f"nav_{page}",
                    use_container_width=True,
                ):

                    go_to(page)

    with right:

        login_col, create_col = (
            st.columns(2)
        )

        with login_col:

            if st.button(
                "Sign in",
                key="nav_signin",
                use_container_width=True,
            ):

                go_to("Sign In")

        with create_col:

            if st.button(
                "Create",
                key="nav_create",
                use_container_width=True,
            ):

                go_to("Create Account")

    st.divider()


# ============================================================
# HOME HERO
# ============================================================

def create_home_hero():

    image_path = (
        ASSETS_DIR
        / "street image.png"
    )

    if not image_path.exists():
        return None

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

    except Exception:

        return None

    image = ImageOps.fit(
        image,
        (1800, 650),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )

    def get_font(
        size,
        bold=False,
    ):

        if bold:

            fonts = [
                "C:/Windows/Fonts/arialbd.ttf",
                "C:/Windows/Fonts/segoeuib.ttf",
            ]

        else:

            fonts = [
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
            ]

        for font in fonts:

            if Path(font).exists():

                return ImageFont.truetype(
                    font,
                    size,
                )

        return ImageFont.load_default()

    kicker = get_font(
        20,
        True,
    )

    title = get_font(
        56,
        True,
    )

    body = get_font(
        24,
        False,
    )

    button = get_font(
        20,
        True,
    )

    overlay = Image.new(
        "RGBA",
        image.size,
        (0, 0, 0, 0),
    )

    overlay_draw = ImageDraw.Draw(
        overlay
    )

    overlay_draw.rounded_rectangle(
        (55, 65, 790, 580),
        radius=30,
        fill=(0, 0, 0, 115),
    )

    image = Image.alpha_composite(
        image.convert("RGBA"),
        overlay,
    )

    draw = ImageDraw.Draw(
        image
    )

    draw.text(
        (100, 110),
        "USE CASES",
        font=kicker,
        fill=(210, 225, 255, 255),
    )

    draw.text(
        (100, 165),
        "Offer efficient routes",
        font=title,
        fill=(255, 255, 255, 255),
    )

    draw.multiline_text(
        (100, 260),
        "Quickly and efficiently route\n"
        "people or goods from A to B.",
        font=body,
        fill=(245, 247, 250, 255),
        spacing=9,
    )

    draw.rounded_rectangle(
        (100, 390, 305, 455),
        radius=32,
        fill=(26, 115, 232, 255),
    )

    draw.text(
        (140, 410),
        "Get started",
        font=button,
        fill=(255, 255, 255, 255),
    )

    return image.convert("RGB")


# ============================================================
# HOME PAGE
# ============================================================

def home_page():

    hero = create_home_hero()

    if hero is not None:

        st.image(
            hero,
            use_container_width=True,
        )

    else:

        st.warning(
            "street image.png was not found "
            "inside the assets folder."
        )

    _, button_col, _ = st.columns(
        [1, 2, 1]
    )

    with button_col:

        if st.button(
            "Get started →",
            key="hero_get_started",
            type="primary",
            use_container_width=True,
        ):

            go_to("Sign In")

    st.write("")

    left, right = st.columns(
        [1.25, 0.75],
        gap="large",
    )

    with left:

        st.caption(
            "AI-POWERED TRANSIT INTELLIGENCE"
        )

        st.title(
            "Understand your transit network."
        )

        st.write(
            "Discover routes, compare scheduled service "
            "patterns, explore route connections and identify "
            "opportunities for further transit service "
            "optimization review."
        )

        st.info(
            "Built from GTFS scheduled transit data. "
            "2,403 GTFS routes analyzed across the current "
            "Delhi demonstration network."
        )

        if st.button(
            "Explore the network →",
            key="home_explore_network",
            type="primary",
        ):

            go_to("Route Map")

    with right:

        bus_path = (
            ASSETS_DIR / "hero_bus.png"
        )

        if bus_path.exists():

            try:

                bus = Image.open(
                    bus_path
                )

                st.image(
                    bus,
                    width=260,
                )

            except Exception:
                pass

    st.divider()

    st.caption(
        "PLAN A ROUTE"
    )

    st.header(
        "Find a route through the network."
    )

    st.write(
        "Choose a starting point and destination "
        "from the stops available in the GTFS dataset."
    )

    stop_names = []

    if (
        not stops_df.empty
        and "stop_name" in stops_df.columns
    ):

        stop_names = (
            stops_df[
                "stop_name"
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )

        stop_names = (
            stop_names[
                stop_names != ""
            ]
            .drop_duplicates()
            .sort_values()
            .tolist()
        )

    if not stop_names:

        stop_names = [
            "No GTFS stops available"
        ]

    from_value = (
        st.session_state.get(
            "route_from",
            "",
        )
    )

    to_value = (
        st.session_state.get(
            "route_to",
            "",
        )
    )

    from_index = (
        stop_names.index(
            from_value
        )
        if from_value in stop_names
        else 0
    )

    to_index = (
        stop_names.index(
            to_value
        )
        if to_value in stop_names
        else 0
    )

    from_col, to_col = (
        st.columns(2)
    )

    with from_col:

        selected_from = st.selectbox(
            "From",
            stop_names,
            index=from_index,
            key="home_from",
        )

    with to_col:

        selected_to = st.selectbox(
            "To",
            stop_names,
            index=to_index,
            key="home_to",
        )

    if st.button(
        "Get Route Map →",
        key="home_get_route",
        type="primary",
    ):

        st.session_state[
            "route_from"
        ] = selected_from

        st.session_state[
            "route_to"
        ] = selected_to

        st.session_state[
            "selected_route"
        ] = "All GTFS Routes"

        go_to("Route Map")

    st.divider()

    left, right = st.columns(
        [0.9, 1.1],
        gap="large",
    )

    with left:

        path = (
            ASSETS_DIR
            / "map_feature.png"
        )

        if path.exists():

            try:

                st.image(
                    Image.open(path),
                    width=330,
                )

            except Exception:
                pass

    with right:

        st.caption(
            "CONNECTED NETWORK"
        )

        st.header(
            "See how your transit network connects."
        )

        st.write(
            "Explore all GTFS routes and stops across "
            "the current Delhi demonstration network."
        )

        if st.button(
            "Open Route Map →",
            key="open_route_map",
        ):

            st.session_state[
                "selected_route"
            ] = "All GTFS Routes"

            go_to("Route Map")

    st.divider()

    left, right = st.columns(
        [1.1, 0.9],
        gap="large",
    )

    with left:

        st.caption(
            "ROUTE ANALYSIS"
        )

        st.header(
            "Explore scheduled service patterns."
        )

        st.write(
            "Compare trip frequency, stop activity, "
            "peak activity, route distance and route "
            "overlap using GTFS-derived characteristics."
        )

        if st.button(
            "Explore routes →",
            key="explore_routes_home",
        ):

            go_to("Route Analysis")

    with right:

        path = (
            ASSETS_DIR
            / "route_feature.png"
        )

        if path.exists():

            try:

                st.image(
                    Image.open(path),
                    width=330,
                )

            except Exception:
                pass

    st.divider()

    st.caption(
        "SERVICE OPTIMIZATION"
    )

    st.header(
        "Identify opportunities for network optimization."
    )

    st.write(
        "Review route pairs with similar scheduled "
        "patterns and overlapping service characteristics."
    )

    a, b, c = st.columns(3)

    with a:

        st.metric(
            "Optimization Candidates",
            f"{OPTIMIZATION_CANDIDATES:,}",
        )

    with b:

        st.metric(
            "High-Priority Reviews",
            f"{HIGH_PRIORITY_REVIEWS:,}",
        )

    with c:

        st.metric(
            "GTFS Routes",
            f"{TOTAL_ROUTES:,}",
        )

    if st.button(
        "Explore optimization →",
        key="home_optimization",
        type="primary",
    ):

        go_to("Optimization")

    st.warning(
        "Recommendations are based on GTFS-derived "
        "scheduled service patterns and route overlap. "
        "Passenger ridership data is not included."
    )

    st.divider()

    st.caption(
        "HOW ROUTERANKER WORKS"
    )

    st.header(
        "From transit data to planning insight."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.subheader(
            "01  Explore"
        )

        st.write(
            "Explore routes, stops and connections."
        )

    with c2:

        st.subheader(
            "02  Analyze"
        )

        st.write(
            "Understand scheduled service intensity."
        )

    with c3:

        st.subheader(
            "03  Optimize"
        )

        st.write(
            "Review potential service optimization opportunities."
        )

    st.divider()

    st.caption(
        "RouteRanker • AI-Powered Transit Intelligence"
    )


# ============================================================
# ROUTE MAP PAGE
# ============================================================

def route_map_page():

    st.title(
        "Route Map"
    )

    st.write(
        "Explore the Delhi GTFS network with realistic "
        "street, satellite and terrain basemaps. "
        "Select an individual route to inspect its "
        "reconstructed GTFS connection."
    )

    # ========================================================
    # NETWORK HEADER
    # ========================================================

    st.info(
        f"Current GTFS network: {NETWORK_CITY} • "
        f"{TOTAL_ROUTES:,} routes • "
        f"{len(stops_df):,} stops"
    )

    # ========================================================
    # CONNECTIVITY SUMMARY
    # ========================================================

    if not stop_connectivity_df.empty:

        connected_stop_count = int(
            (
                stop_connectivity_df[
                    "route_count"
                ] > 1
            ).sum()
        )

        maximum_route_count = int(
            stop_connectivity_df[
                "route_count"
            ].max()
        )

        highly_connected_count = int(
            (
                stop_connectivity_df[
                    "route_count"
                ] >= 10
            ).sum()
        )

    else:

        connected_stop_count = 0
        maximum_route_count = 0
        highly_connected_count = 0

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Connected Stops",
            f"{connected_stop_count:,}",
        )

    with c2:

        st.metric(
            "Most Connected Stop",
            f"{maximum_route_count} routes",
        )

    with c3:

        st.metric(
            "High-Connectivity Stops",
            f"{highly_connected_count:,}",
        )

    st.caption(
        "Connectivity is calculated from GTFS route-stop "
        "relationships. It does not represent passenger demand."
    )

    st.divider()

    # ========================================================
    # FROM / TO
    # ========================================================

    st.subheader(
        "Plan from a GTFS stop"
    )

    stop_names = []

    if (
        not stops_df.empty
        and "stop_name" in stops_df.columns
    ):

        stop_names = (
            stops_df[
                "stop_name"
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )

        stop_names = (
            stop_names[
                stop_names != ""
            ]
            .drop_duplicates()
            .sort_values()
            .tolist()
        )

    if not stop_names:

        stop_names = [
            "No GTFS stops available"
        ]

    current_from = (
        st.session_state.get(
            "route_from",
            "",
        )
    )

    current_to = (
        st.session_state.get(
            "route_to",
            "",
        )
    )

    from_index = (
        stop_names.index(
            current_from
        )
        if current_from in stop_names
        else 0
    )

    to_index = (
        stop_names.index(
            current_to
        )
        if current_to in stop_names
        else 0
    )

    from_col, to_col = (
        st.columns(2)
    )

    with from_col:

        route_from = st.selectbox(
            "From",
            stop_names,
            index=from_index,
            key="map_from",
        )

    with to_col:

        route_to = st.selectbox(
            "To",
            stop_names,
            index=to_index,
            key="map_to",
        )

    st.session_state[
        "route_from"
    ] = route_from

    st.session_state[
        "route_to"
    ] = route_to

    # ========================================================
    # ROUTE SELECTOR
    # ========================================================

    st.subheader(
        "Select GTFS route"
    )

    route_id_col = find_column(
        routes_df,
        ["route_id"],
    )

    route_name_col = find_column(
        routes_df,
        ["route_long_name"],
    )

    if not route_id_col:

        st.error(
            "route_id was not found in routes.txt."
        )

        return

    # Create lookup once per rerun without iterating
    # unnecessarily over the entire dataframe.
    route_lookup_df = routes_df[
        [
            route_id_col
        ]
        + (
            [route_name_col]
            if route_name_col
            else []
        )
    ].copy()

    route_lookup_df[
        route_id_col
    ] = route_lookup_df[
        route_id_col
    ].astype(str)

    if route_name_col:

        route_lookup_df[
            route_name_col
        ] = (
            route_lookup_df[
                route_name_col
            ]
            .fillna("")
            .astype(str)
        )

    route_labels = [
        "All GTFS Routes"
    ]

    route_label_to_id = {}

    for row in route_lookup_df.itertuples(
        index=False
    ):

        route_id = str(
            getattr(
                row,
                route_id_col,
            )
        )

        if route_name_col:

            route_name = str(
                getattr(
                    row,
                    route_name_col,
                )
            ).strip()

        else:

            route_name = ""

        if (
            not route_name
            or route_name.lower() == "nan"
        ):

            route_name = "Unnamed route"

        label = (
            f"{NETWORK_CITY} • "
            f"{route_id} • "
            f"{route_name}"
        )

        route_labels.append(
            label
        )

        route_label_to_id[
            label
        ] = route_id

    current_selection = (
        st.session_state.get(
            "selected_route",
            "All GTFS Routes",
        )
    )

    if (
        current_selection
        == "All GTFS Routes"
    ):

        default_index = 0

    else:

        matching = [
            i
            for i, label in enumerate(
                route_labels
            )
            if label
            == current_selection
        ]

        default_index = (
            matching[0]
            if matching
            else 0
        )

    selected_label = st.selectbox(
        "Route",
        route_labels,
        index=default_index,
        key="gtfs_route_selector",
    )

    st.session_state[
        "selected_route"
    ] = selected_label

    # ========================================================
    # MAP CONTROLS
    # ========================================================

    st.subheader(
        "Map display"
    )

    map_col1, map_col2, map_col3 = (
        st.columns(3)
    )

    with map_col1:

        map_style = st.radio(
            "Basemap",
            [
                "Map",
                "Satellite",
                "Terrain",
            ],
            horizontal=True,
            key="route_map_style",
        )

    with map_col2:

        show_connectivity = st.checkbox(
            "Show route connectivity",
            value=True,
            key="show_route_connectivity",
        )

    with map_col3:

        show_stops = st.checkbox(
            "Show GTFS stops",
            value=False,
            key="show_gtfs_stops",
        )

    # ========================================================
    # CONNECTIVITY LIMIT
    # ========================================================

    if (
        show_connectivity
        and not stop_connectivity_df.empty
    ):

        connectivity_limit = st.slider(
            "Connectivity points",
            min_value=100,
            max_value=min(
                500,
                len(
                    stop_connectivity_df
                ),
            ),
            value=min(
                250,
                len(
                    stop_connectivity_df
                ),
            ),
            step=50,
            key="connectivity_limit",
            help=(
                "The most connected GTFS stops "
                "are displayed first."
            ),
        )

    else:

        connectivity_limit = 0

    # ========================================================
    # MAP CENTER
    # ========================================================

    stops_lookup = load_stops_lookup()

    if not stops_lookup.empty:

        center_lat = float(
            stops_lookup[
                "stop_lat"
            ].mean()
        )

        center_lon = float(
            stops_lookup[
                "stop_lon"
            ].mean()
        )

    else:

        center_lat = 28.6139
        center_lon = 77.2090

    # ========================================================
    # ESRI BASEMAPS
    # ========================================================

    ESRI_ATTR = (
        "Tiles © Esri — "
        "Source: Esri, Maxar, Earthstar Geographics, "
        "and the GIS User Community"
    )

    ESRI_STREET = (
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "World_Street_Map/MapServer/"
        "tile/{z}/{y}/{x}"
    )

    ESRI_IMAGERY = (
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "World_Imagery/MapServer/"
        "tile/{z}/{y}/{x}"
    )

    ESRI_REFERENCE = (
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "Reference/"
        "World_Boundaries_and_Places/"
        "MapServer/"
        "tile/{z}/{y}/{x}"
    )

    ESRI_TOPO = (
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/"
        "World_Topo_Map/MapServer/"
        "tile/{z}/{y}/{x}"
    )

    # ========================================================
    # CREATE MAP
    # ========================================================

    transit_map = folium.Map(
        location=[
            center_lat,
            center_lon,
        ],
        zoom_start=11,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )

    # --------------------------------------------------------
    # REALISTIC MAP
    # --------------------------------------------------------

    if map_style == "Map":

        folium.TileLayer(
            tiles=ESRI_STREET,
            attr=ESRI_ATTR,
            name="Map",
            control=False,
            max_zoom=19,
        ).add_to(
            transit_map
        )

    # --------------------------------------------------------
    # SATELLITE + LABELS
    # --------------------------------------------------------

    elif map_style == "Satellite":

        folium.TileLayer(
            tiles=ESRI_IMAGERY,
            attr=ESRI_ATTR,
            name="Satellite",
            control=False,
            max_zoom=19,
        ).add_to(
            transit_map
        )

        folium.TileLayer(
            tiles=ESRI_REFERENCE,
            attr=ESRI_ATTR,
            name="Places & Labels",
            overlay=True,
            control=False,
            max_zoom=19,
        ).add_to(
            transit_map
        )

    # --------------------------------------------------------
    # TERRAIN
    # --------------------------------------------------------

    else:

        folium.TileLayer(
            tiles=ESRI_TOPO,
            attr=ESRI_ATTR,
            name="Terrain",
            control=False,
            max_zoom=19,
        ).add_to(
            transit_map
        )

    # ========================================================
    # SELECTED ROUTE / ALL ROUTES
    # ========================================================

    selected_route_id = None

    if (
        selected_label
        != "All GTFS Routes"
    ):

        selected_route_id = (
            route_label_to_id[
                selected_label
            ]
        )

    # ========================================================
    # ALL GTFS ROUTES
    # ========================================================

    if (
        selected_label
        == "All GTFS Routes"
    ):

        full_geojson = (
            load_full_network_geojson()
        )

        if full_geojson[
            "features"
        ]:

            folium.GeoJson(
                full_geojson,
                name="All GTFS Routes",
                style_function=lambda feature: {
                    "color": "#1a73e8",
                    "weight": 1.6,
                    "opacity": 0.42,
                },
                highlight_function=lambda feature: {
                    "color": "#0b57d0",
                    "weight": 3,
                    "opacity": 0.8,
                },
            ).add_to(
                transit_map
            )

        # ----------------------------------------------------
        # Fit all routes
        # ----------------------------------------------------

        all_coordinates = []

        geometry_index = (
            load_route_geometry_index()
        )

        for coordinates in (
            geometry_index.values()
        ):

            if coordinates:

                simplified = (
                    simplify_coordinates(
                        coordinates,
                        max_points=20,
                    )
                )

                all_coordinates.extend(
                    simplified
                )

        if all_coordinates:

            lats = [
                point[0]
                for point in all_coordinates
            ]

            lons = [
                point[1]
                for point in all_coordinates
            ]

            transit_map.fit_bounds(
                [
                    [
                        min(lats),
                        min(lons),
                    ],
                    [
                        max(lats),
                        max(lons),
                    ],
                ],
                padding=(25, 25),
            )

    # ========================================================
    # SELECTED ROUTE
    # ========================================================

    else:

        geometry_index = (
            load_route_geometry_index()
        )

        selected_coordinates = (
            geometry_index.get(
                str(selected_route_id),
                [],
            )
        )

        if selected_coordinates:

            # ------------------------------------------------
            # White casing
            # ------------------------------------------------

            folium.PolyLine(
                selected_coordinates,
                color="#ffffff",
                weight=10,
                opacity=0.95,
            ).add_to(
                transit_map
            )

            # ------------------------------------------------
            # Main route line
            # ------------------------------------------------

            folium.PolyLine(
                selected_coordinates,
                color="#1a73e8",
                weight=6,
                opacity=1.0,
                tooltip=(
                    f"{NETWORK_CITY} • "
                    f"Route {selected_route_id}"
                ),
            ).add_to(
                transit_map
            )

            # ------------------------------------------------
            # Route stop connections
            # ------------------------------------------------

            selected_stops = (
                get_route_stop_coordinates(
                    selected_route_id
                )
            )

            if not selected_stops.empty:

                # Draw the stop-to-stop connection
                # using the GTFS representative trip.
                stop_coordinates = []

                for _, stop in (
                    selected_stops.iterrows()
                ):

                    lat = safe_number(
                        stop["stop_lat"],
                        None,
                    )

                    lon = safe_number(
                        stop["stop_lon"],
                        None,
                    )

                    if (
                        lat is not None
                        and lon is not None
                    ):

                        stop_coordinates.append(
                            (
                                lat,
                                lon,
                            )
                        )

                if len(
                    stop_coordinates
                ) >= 2:

                    folium.PolyLine(
                        stop_coordinates,
                        color="#174ea6",
                        weight=3,
                        opacity=0.55,
                        dash_array="5, 8",
                        tooltip=(
                            "GTFS stop-to-stop "
                            "connection"
                        ),
                    ).add_to(
                        transit_map
                    )

                # --------------------------------------------
                # Selected route stops
                # --------------------------------------------

                if show_stops:

                    stop_layer = (
                        folium.FeatureGroup(
                            name=(
                                "Selected Route Stops"
                            ),
                            show=True,
                        )
                    )

                    # Limit visual points for speed.
                    display_stops = (
                        selected_stops.head(
                            400
                        )
                    )

                    for _, stop in (
                        display_stops.iterrows()
                    ):

                        lat = safe_number(
                            stop[
                                "stop_lat"
                            ],
                            None,
                        )

                        lon = safe_number(
                            stop[
                                "stop_lon"
                            ],
                            None,
                        )

                        if (
                            lat is None
                            or lon is None
                        ):
                            continue

                        stop_name = str(
                            stop.get(
                                "stop_name",
                                "GTFS Stop",
                            )
                        )

                        folium.CircleMarker(
                            location=[
                                lat,
                                lon,
                            ],
                            radius=3.5,
                            color="#174ea6",
                            weight=1,
                            fill=True,
                            fill_color="#ffffff",
                            fill_opacity=0.95,
                            tooltip=(
                                f"{stop_name}"
                            ),
                        ).add_to(
                            stop_layer
                        )

                    stop_layer.add_to(
                        transit_map
                    )

            # ------------------------------------------------
            # Automatic selected route zoom
            # ------------------------------------------------

            lats = [
                point[0]
                for point in selected_coordinates
            ]

            lons = [
                point[1]
                for point in selected_coordinates
            ]

            if lats and lons:

                transit_map.fit_bounds(
                    [
                        [
                            min(lats),
                            min(lons),
                        ],
                        [
                            max(lats),
                            max(lons),
                        ],
                    ],
                    padding=(35, 35),
                )

        else:

            st.warning(
                f"Route geometry for route "
                f"{selected_route_id} was not found "
                f"in route_geometry.csv."
            )

    # ========================================================
    # CONNECTIVITY
    # ========================================================

    if (
        show_connectivity
        and not stop_connectivity_df.empty
    ):

        connectivity_layer = (
            folium.FeatureGroup(
                name="Route Connectivity",
                show=True,
            )
        )

        connectivity_display = (
            stop_connectivity_df[
                stop_connectivity_df[
                    "route_count"
                ] > 1
            ]
            .sort_values(
                "route_count",
                ascending=False,
            )
            .head(
                connectivity_limit
            )
        )

        # When a specific route is selected,
        # show only the connectivity points
        # relevant to that route.
        if selected_route_id:

            selected_route_stops = (
                get_route_stop_coordinates(
                    selected_route_id
                )
            )

            if not selected_route_stops.empty:

                relevant_stop_ids = set(
                    selected_route_stops[
                        "stop_id"
                    ]
                    .astype(str)
                    .tolist()
                )

                connectivity_display = (
                    connectivity_display[
                        connectivity_display[
                            "stop_id"
                        ]
                        .astype(str)
                        .isin(
                            relevant_stop_ids
                        )
                    ]
                )

        for _, stop in (
            connectivity_display.iterrows()
        ):

            lat = safe_number(
                stop["stop_lat"],
                None,
            )

            lon = safe_number(
                stop["stop_lon"],
                None,
            )

            route_count = int(
                safe_number(
                    stop["route_count"],
                    0,
                )
            )

            if (
                lat is None
                or lon is None
                or route_count <= 1
            ):
                continue

            stop_name = str(
                stop.get(
                    "stop_name",
                    "GTFS Stop",
                )
            )

            if route_count >= 31:

                radius = 10
                level = "Major connection"

            elif route_count >= 16:

                radius = 8
                level = "High connectivity"

            elif route_count >= 6:

                radius = 6
                level = "Moderate connectivity"

            else:

                radius = 4
                level = "Connected stop"

            folium.CircleMarker(
                location=[
                    lat,
                    lon,
                ],
                radius=radius,
                weight=2,
                color="#fbbc04",
                fill=True,
                fill_color="#fbbc04",
                fill_opacity=0.75,
                tooltip=(
                    f"{stop_name} • "
                    f"{route_count} routes connected"
                ),
                popup=(
                    f"Stop: {stop_name}<br>"
                    f"Stop ID: {stop['stop_id']}<br>"
                    f"Routes serving stop: "
                    f"{route_count}<br>"
                    f"Connectivity: {level}"
                ),
            ).add_to(
                connectivity_layer
            )

        connectivity_layer.add_to(
            transit_map
        )

    # ========================================================
    # ALL GTFS STOPS
    # ========================================================

    if (
        show_stops
        and selected_label
        == "All GTFS Routes"
        and not stops_lookup.empty
    ):

        stop_layer = (
            folium.FeatureGroup(
                name="All GTFS Stops",
                show=True,
            )
        )

        # Keep rendering manageable.
        stop_display = (
            stops_lookup.head(
                1000
            )
        )

        for _, stop in (
            stop_display.iterrows()
        ):

            lat = safe_number(
                stop["stop_lat"],
                None,
            )

            lon = safe_number(
                stop["stop_lon"],
                None,
            )

            if (
                lat is None
                or lon is None
            ):
                continue

            stop_name = str(
                stop.get(
                    "stop_name",
                    "GTFS Stop",
                )
            )

            folium.CircleMarker(
                location=[
                    lat,
                    lon,
                ],
                radius=2,
                weight=1,
                color="#5f6368",
                fill=True,
                fill_color="#ffffff",
                fill_opacity=0.55,
                tooltip=(
                    f"{NETWORK_CITY} • "
                    f"{stop_name}"
                ),
            ).add_to(
                stop_layer
            )

        stop_layer.add_to(
            transit_map
        )

    # ========================================================
    # FROM / TO MARKERS
    # ========================================================

    if not stops_lookup.empty:

        from_matches = (
            stops_lookup[
                stops_lookup[
                    "stop_name"
                ]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                == str(route_from)
                .strip()
                .lower()
            ]
        )

        to_matches = (
            stops_lookup[
                stops_lookup[
                    "stop_name"
                ]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                == str(route_to)
                .strip()
                .lower()
            ]
        )

        # ----------------------------------------------------
        # FROM
        # ----------------------------------------------------

        if not from_matches.empty:

            row = from_matches.iloc[0]

            lat = safe_number(
                row["stop_lat"],
                None,
            )

            lon = safe_number(
                row["stop_lon"],
                None,
            )

            if (
                lat is not None
                and lon is not None
            ):

                folium.CircleMarker(
                    location=[
                        lat,
                        lon,
                    ],
                    radius=8,
                    color="#188038",
                    weight=3,
                    fill=True,
                    fill_color="#34a853",
                    fill_opacity=1,
                    tooltip=(
                        f"FROM • "
                        f"{route_from}"
                    ),
                    popup=(
                        f"<b>FROM</b><br>"
                        f"{NETWORK_CITY}<br>"
                        f"{route_from}"
                    ),
                ).add_to(
                    transit_map
                )

        # ----------------------------------------------------
        # TO
        # ----------------------------------------------------

        if not to_matches.empty:

            row = to_matches.iloc[0]

            lat = safe_number(
                row["stop_lat"],
                None,
            )

            lon = safe_number(
                row["stop_lon"],
                None,
            )

            if (
                lat is not None
                and lon is not None
            ):

                folium.CircleMarker(
                    location=[
                        lat,
                        lon,
                    ],
                    radius=8,
                    color="#c5221f",
                    weight=3,
                    fill=True,
                    fill_color="#ea4335",
                    fill_opacity=1,
                    tooltip=(
                        f"TO • "
                        f"{route_to}"
                    ),
                    popup=(
                        f"<b>TO</b><br>"
                        f"{NETWORK_CITY}<br>"
                        f"{route_to}"
                    ),
                ).add_to(
                    transit_map
                )

    # ========================================================
    # SELECTED ROUTE INFORMATION LABEL
    # ========================================================

    if selected_route_id:

        folium.Marker(
            [
                center_lat,
                center_lon,
            ],
            tooltip=(
                f"{NETWORK_CITY} • "
                f"Route {selected_route_id}"
            ),
            popup=(
                f"{NETWORK_CITY}<br>"
                f"Selected GTFS Route<br>"
                f"{selected_route_id}"
            ),
            icon=folium.DivIcon(
                html=(
                    '<div style="'
                    'font-size:13px;'
                    'font-weight:700;'
                    'color:#202124;'
                    'background:white;'
                    'padding:5px 9px;'
                    'border-radius:6px;'
                    'border:1px solid #dadce0;'
                    'box-shadow:0 1px 4px rgba(0,0,0,.18);'
                    '">'
                    f'Route {selected_route_id}'
                    '</div>'
                ),
            ),
        ).add_to(
            transit_map
        )

    # ========================================================
    # MAP DISPLAY
    # ========================================================

    st_folium(
        transit_map,
        width=None,
        height=700,
        returned_objects=[],
    )

    # ========================================================
    # MAP EXPLANATION
    # ========================================================

    st.caption(
        "Map data: GTFS route geometry and stops. "
        "Basemap: Esri. RouteRanker does not use Google Maps "
        "data and does not provide live traffic or live vehicle "
        "positions."
    )

    st.divider()

    # ========================================================
    # CONNECTIVITY LEGEND
    # ========================================================

    st.subheader(
        "Connectivity overview"
    )

    legend1, legend2, legend3, legend4 = (
        st.columns(4)
    )

    with legend1:

        st.metric(
            "Connected",
            "2–5 routes",
        )

    with legend2:

        st.metric(
            "Moderate",
            "6–15 routes",
        )

    with legend3:

        st.metric(
            "High",
            "16–30 routes",
        )

    with legend4:

        st.metric(
            "Major",
            "31+ routes",
        )

    if not stop_connectivity_df.empty:

        st.caption(
            "Connectivity points are calculated from "
            "GTFS stop and route relationships. Larger "
            "points represent stops served by more routes."
        )

        st.divider()

        st.subheader(
            "Most connected stops"
        )

        top_connected = (
            stop_connectivity_df[
                [
                    "stop_id",
                    "stop_name",
                    "route_count",
                    "stop_lat",
                    "stop_lon",
                ]
            ]
            .sort_values(
                "route_count",
                ascending=False,
            )
            .head(15)
            .copy()
        )

        top_connected.insert(
            0,
            "City",
            NETWORK_CITY,
        )

        top_connected.columns = [
            "City",
            "Stop ID",
            "Stop Name",
            "Routes Connected",
            "Latitude",
            "Longitude",
        ]

        st.dataframe(
            top_connected,
            use_container_width=True,
            hide_index=True,
        )

    # ========================================================
    # ROUTE INFORMATION
    # ========================================================

    st.divider()

    if (
        selected_label
        == "All GTFS Routes"
    ):

        st.subheader(
            f"All {TOTAL_ROUTES:,} GTFS Routes — "
            f"{NETWORK_CITY}"
        )

        st.write(
            "All routes from routes.txt are represented "
            "on the map. Use the route selector above "
            "to isolate one route."
        )

        route_table = routes_df.copy()

        display_columns = []

        if route_id_col:

            display_columns.append(
                route_id_col
            )

        if route_name_col:

            display_columns.append(
                route_name_col
            )

        route_short_col = find_column(
            routes_df,
            ["route_short_name"],
        )

        route_type_col = find_column(
            routes_df,
            ["route_type"],
        )

        if route_short_col:

            display_columns.append(
                route_short_col
            )

        if route_type_col:

            display_columns.append(
                route_type_col
            )

        if display_columns:

            display = route_table[
                display_columns
            ].copy()

            display.insert(
                0,
                "City",
                NETWORK_CITY,
            )

            st.dataframe(
                display.head(300),
                use_container_width=True,
                height=420,
            )

            st.caption(
                f"Showing the first 300 routes in the "
                f"table. The map contains the full "
                f"{TOTAL_ROUTES:,}-route network."
            )

    else:

        rid = route_label_to_id[
            selected_label
        ]

        selected_rows = routes_df[
            routes_df[
                route_id_col
            ]
            .astype(str)
            == str(rid)
        ]

        if not selected_rows.empty:

            row = selected_rows.iloc[0]

            st.subheader(
                f"{NETWORK_CITY} • Route {rid}"
            )

            info1, info2, info3 = (
                st.columns(3)
            )

            with info1:

                st.metric(
                    "City",
                    NETWORK_CITY,
                )

            with info2:

                st.metric(
                    "Route ID",
                    str(rid),
                )

            with info3:

                if route_name_col:

                    st.metric(
                        "Route Name",
                        str(
                            row[
                                route_name_col
                            ]
                        ),
                    )

            selected_route_stops = (
                get_route_stop_coordinates(
                    rid
                )
            )

            if not selected_route_stops.empty:

                st.caption(
                    f"Representative GTFS connection: "
                    f"{len(selected_route_stops):,} stops"
                )

            st.dataframe(
                selected_rows,
                use_container_width=True,
            )

    st.info(
        "GTFS route geometry is reconstructed from the "
        "available route geometry data. A selected route "
        "shows its representative GTFS stop-to-stop "
        "connection. Connectivity is based on scheduled "
        "GTFS route-stop relationships. This is not live "
        "vehicle tracking and does not represent passenger "
        "ridership."
    )


# ============================================================
# ROUTE ANALYSIS
# ============================================================

def route_analysis_page():

    st.title(
        "Route Analysis"
    )

    st.write(
        "Explore route-level scheduled service characteristics "
        "derived from GTFS data."
    )

    if route_profile.empty:

        st.error(
            "Route profile data was not found."
        )

        return

    route_id_col = find_column(
        route_profile,
        ["route_id"],
    )

    route_name_col = find_column(
        route_profile,
        [
            "route_long_name",
            "route_name",
        ],
    )

    if not route_id_col:

        st.error(
            "route_id column was not found."
        )

        return

    route_ids = (
        route_profile[
            route_id_col
        ]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    selected_route = st.selectbox(
        "Select route",
        route_ids,
        key="analysis_route",
    )

    rows = route_profile[
        route_profile[
            route_id_col
        ]
        .astype(str)
        == str(selected_route)
    ]

    if rows.empty:

        st.warning(
            "Route information was not found."
        )

        return

    row = rows.iloc[0]

    route_name = (
        str(
            row[
                route_name_col
            ]
        )
        if route_name_col
        else selected_route
    )

    st.caption(
        f"{NETWORK_CITY} • ROUTE ANALYSIS"
    )

    st.header(
        f"Route {selected_route}"
    )

    st.write(
        f"**Route name:** {route_name}"
    )

    metrics = [
        (
            "Trip Frequency",
            "trip_frequency",
        ),
        (
            "Total Stop Activity",
            "total_stop_activity",
        ),
        (
            "Average Hourly Activity",
            "avg_hourly_activity",
        ),
        (
            "Peak Stop Activity",
            "peak_stop_activity",
        ),
        (
            "Average Stops / Trip",
            "avg_stops_per_trip",
        ),
        (
            "Average Stop-Route Overlap",
            "avg_stop_route_overlap",
        ),
    ]

    cols = st.columns(3)

    for i, (
        label,
        column_name,
    ) in enumerate(metrics):

        actual_column = find_column(
            route_profile,
            [column_name],
        )

        value = (
            row[actual_column]
            if actual_column
            else 0
        )

        with cols[i % 3]:

            st.metric(
                label,
                f"{safe_number(value):,.2f}",
            )

    st.divider()

    st.subheader(
        "Route data"
    )

    st.dataframe(
        rows.T,
        use_container_width=True,
    )

    st.info(
        "GTFS-derived scheduled activity is not passenger "
        "ridership."
    )


# ============================================================
# OPTIMIZATION
# ============================================================

def optimization_page():

    st.title(
        "Optimization Recommendations"
    )

    st.write(
        "Review route pairs identified by RouteRanker "
        "for potential service optimization based on "
        "scheduled GTFS patterns and route overlap."
    )

    if optimization_df.empty:

        st.error(
            "The optimization dataset could not be loaded."
        )

        st.write(
            "RouteRanker looked inside:"
        )

        st.code(
            str(DATA_DIR)
        )

        st.write(
            "Expected file:"
        )

        st.code(
            "high_priority_route_review.csv"
        )

        st.write(
            "Available CSV files:"
        )

        csv_files = [
            p.name
            for p in DATA_DIR.glob("*.csv")
        ]

        if csv_files:

            for filename in csv_files:

                st.write(
                    f"• {filename}"
                )

        else:

            st.write(
                "No CSV files were found."
            )

        return

    st.warning(
        "These are planning-review recommendations, "
        "not automatic route merger decisions. "
        "Passenger ridership data is not included in "
        "the current GTFS dataset."
    )

    total_records = len(
        optimization_df
    )

    candidates_display = (
        total_records
        if total_records > 0
        else OPTIMIZATION_CANDIDATES
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Optimization Candidates",
            f"{candidates_display:,}",
        )

    with c2:

        st.metric(
            "High-Priority Reviews",
            f"{HIGH_PRIORITY_REVIEWS:,}",
        )

    with c3:

        st.metric(
            "GTFS Routes",
            f"{TOTAL_ROUTES:,}",
        )

    st.divider()

    route1_col = find_column(
        optimization_df,
        [
            "route_id_1",
            "route1",
            "route_a",
            "route_id_a",
            "route_id_x",
            "route_1",
        ],
    )

    route2_col = find_column(
        optimization_df,
        [
            "route_id_2",
            "route2",
            "route_b",
            "route_id_b",
            "route_id_y",
            "route_2",
        ],
    )

    score_col = find_column(
        optimization_df,
        [
            "optimization_score",
            "score",
            "similarity_score",
            "jaccard",
            "jaccard_similarity",
        ],
    )

    priority_col = find_column(
        optimization_df,
        [
            "priority",
            "review_priority",
            "optimization_priority",
        ],
    )

    recommendation_col = find_column(
        optimization_df,
        [
            "recommendation",
            "optimization_recommendation",
            "review_recommendation",
            "action",
        ],
    )

    display_df = optimization_df.copy()

    display_df.insert(
        0,
        "City",
        NETWORK_CITY,
    )

    if route1_col:

        display_df[
            "Route A"
        ] = display_df[
            route1_col
        ].astype(str)

    if route2_col:

        display_df[
            "Route B"
        ] = display_df[
            route2_col
        ].astype(str)

    search = st.text_input(
        "Search recommendations",
        placeholder=(
            "Search route ID, route name or city"
        ),
        key="optimization_search",
    )

    if search.strip():

        search_mask = (
            display_df
            .astype(str)
            .apply(
                lambda column:
                column.str.contains(
                    search,
                    case=False,
                    na=False,
                )
            )
            .any(axis=1)
        )

        display_df = display_df[
            search_mask
        ]

    if priority_col:

        priority_values = sorted(
            optimization_df[
                priority_col
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        priority_filter = (
            st.selectbox(
                "Priority filter",
                ["All"]
                + priority_values,
                key="optimization_filter",
            )
        )

        if priority_filter != "All":

            display_df = display_df[
                display_df[
                    priority_col
                ]
                .astype(str)
                == priority_filter
            ]

    st.write(
        f"Showing {len(display_df):,} "
        "optimization recommendations."
    )

    preferred_columns = [
        "City",
        "Route A",
        "Route B",
    ]

    if priority_col:
        preferred_columns.append(
            priority_col
        )

    if score_col:
        preferred_columns.append(
            score_col
        )

    if recommendation_col:
        preferred_columns.append(
            recommendation_col
        )

    available_columns = [
        col
        for col in preferred_columns
        if col in display_df.columns
    ]

    if available_columns:

        table_df = display_df[
            available_columns
        ].copy()

    else:

        table_df = display_df.copy()

    st.dataframe(
        table_df,
        use_container_width=True,
        height=500,
    )

    st.divider()

    st.subheader(
        "Detailed route-pair review"
    )

    if display_df.empty:

        st.info(
            "No optimization records match your search."
        )

        return

    selected_index = st.selectbox(
        "Select a recommendation",
        display_df.index.tolist(),
        format_func=lambda x:
        f"Recommendation {x + 1}",
        key="optimization_selected",
    )

    selected = display_df.loc[
        selected_index
    ]

    r1, r2 = st.columns(2)

    with r1:

        st.caption(
            "CITY"
        )

        st.subheader(
            NETWORK_CITY
        )

        if route1_col:

            st.write(
                f"**Route A:** "
                f"{selected[route1_col]}"
            )

    with r2:

        st.caption(
            "ROUTE PAIR"
        )

        if route2_col:

            st.write(
                f"**Route B:** "
                f"{selected[route2_col]}"
            )

        else:

            st.write(
                "Route pair information"
            )

    m1, m2, m3 = st.columns(3)

    with m1:

        if score_col:

            score = safe_number(
                selected[
                    score_col
                ]
            )

            st.metric(
                "Optimization Score",
                f"{score:.2f}",
            )

        else:

            st.metric(
                "Optimization Score",
                "Available in dataset",
            )

    with m2:

        if priority_col:

            st.metric(
                "Priority",
                str(
                    selected[
                        priority_col
                    ]
                ),
            )

        else:

            st.metric(
                "Priority",
                "Review",
            )

    with m3:

        st.metric(
            "City",
            NETWORK_CITY,
        )

    st.write("")

    if recommendation_col:

        recommendation = str(
            selected[
                recommendation_col
            ]
        )

        st.success(
            recommendation
        )

    else:

        st.success(
            "Review this route pair for potential "
            "consolidation, coordination or other "
            "service optimization. Validate the result "
            "with passenger, operational and field data "
            "before making a service change."
        )

    with st.expander(
        "View complete optimization record"
    ):

        full_record = (
            selected
            .to_frame("Value")
        )

        st.dataframe(
            full_record,
            use_container_width=True,
        )

    st.info(
        "A high similarity or optimization score does "
        "not prove that a route should be removed or merged. "
        "The current analysis uses GTFS-derived scheduled "
        "service characteristics."
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

def model_performance_page():

    st.title(
        "Model Performance"
    )

    st.write(
        "Machine-learning results for the current "
        "GTFS demonstration network."
    )

    a, b, c = st.columns(3)

    with a:

        st.metric(
            "Random Forest Accuracy",
            "97.92%",
        )

    with b:

        st.metric(
            "XGBoost Accuracy",
            "97.09%",
        )

    with c:

        st.metric(
            "Selected Model",
            "Random Forest",
        )

    st.divider()

    st.header(
        "Clustering"
    )

    a, b, c = st.columns(3)

    with a:

        st.metric(
            "KMeans Clusters",
            "2",
        )

    with b:

        st.metric(
            "KMeans Silhouette",
            "0.4591",
        )

    with c:

        st.metric(
            "DBSCAN Silhouette",
            "0.4307",
        )

    a, b, c = st.columns(3)

    with a:

        st.metric(
            "DBSCAN Clusters",
            "3",
        )

    with b:

        st.metric(
            "DBSCAN Noise",
            "52",
        )

    with c:

        st.metric(
            "PCA Variance",
            "69.30%",
        )

    st.divider()

    st.header(
        "Random Forest Feature Importance"
    )

    importance = pd.DataFrame(
        {
            "Feature": [
                "Average hourly activity",
                "Total stop activity",
                "Trip frequency",
                "Peak stop activity",
                "Average stops per trip",
                "Median route distance",
                "Average stop-route overlap",
                "Peak hour",
            ],
            "Importance": [
                0.291554,
                0.265143,
                0.201722,
                0.174497,
                0.026635,
                0.021398,
                0.010534,
                0.008516,
            ],
        }
    )

    st.bar_chart(
        importance.set_index(
            "Feature"
        )
    )

    st.info(
        "The classification target represents scheduled "
        "service intensity derived from GTFS features. "
        "It is not a passenger-demand prediction."
    )


# ============================================================
# SIGN IN
# ============================================================

def sign_in_page():

    st.title(
        "Sign in to RouteRanker"
    )

    st.write(
        "Access your RouteRanker workspace."
    )

    _, center, _ = st.columns(
        [1, 2, 1]
    )

    with center:

        username = st.text_input(
            "Email or username",
        )

        password = st.text_input(
            "Password",
            type="password",
        )

        if st.button(
            "Sign in",
            type="primary",
            use_container_width=True,
        ):

            if (
                username.strip()
                and password.strip()
            ):

                st.session_state[
                    "logged_in"
                ] = True

                st.session_state[
                    "username"
                ] = username.strip()

                go_to("Home")

            else:

                st.error(
                    "Enter both username and password."
                )

        st.write("")

        if st.button(
            "Create an account →",
            use_container_width=True,
        ):

            go_to("Create Account")


# ============================================================
# CREATE ACCOUNT
# ============================================================

def create_account_page():

    st.title(
        "Create your RouteRanker account"
    )

    st.write(
        "Create an account to continue."
    )

    _, center, _ = st.columns(
        [1, 2, 1]
    )

    with center:

        name = st.text_input(
            "Full name"
        )

        email = st.text_input(
            "Email"
        )

        password = st.text_input(
            "Password",
            type="password",
        )

        confirm = st.text_input(
            "Confirm password",
            type="password",
        )

        if st.button(
            "Create account",
            type="primary",
            use_container_width=True,
        ):

            if not name.strip():

                st.error(
                    "Enter your name."
                )

            elif not email.strip():

                st.error(
                    "Enter your email."
                )

            elif not password:

                st.error(
                    "Create a password."
                )

            elif password != confirm:

                st.error(
                    "Passwords do not match."
                )

            else:

                st.session_state[
                    "logged_in"
                ] = True

                st.session_state[
                    "username"
                ] = email

                go_to("Home")

        st.write("")

        if st.button(
            "Already have an account? Sign in →",
            use_container_width=True,
        ):

            go_to("Sign In")


# ============================================================
# PAGE ROUTER
# ============================================================

show_navigation()

page = st.session_state[
    "page"
]

if page == "Home":

    home_page()

elif page == "Route Map":

    route_map_page()

elif page == "Route Analysis":

    route_analysis_page()

elif page == "Optimization":

    optimization_page()

elif page == "Model Performance":

    model_performance_page()

elif page == "Sign In":

    sign_in_page()

elif page == "Create Account":

    create_account_page()

else:

    home_page()