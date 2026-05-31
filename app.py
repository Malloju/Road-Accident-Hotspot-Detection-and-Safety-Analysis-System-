from pathlib import Path

import folium
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from folium import Element
from folium.features import DivIcon
from folium.plugins import Fullscreen, MarkerCluster, MiniMap


BASE_DIR = Path(__file__).resolve().parent
ACCIDENTS_PATH = BASE_DIR / "clustered_accidents.csv"

DANGER_ORDER = ["Safe", "Moderate", "Dangerous", "Avoid"]
TIME_OPTIONS = ["All", "Morning", "Afternoon", "Night"]
TIME_LABELS = {
    "morning": "Morning",
    "afternoon": "Afternoon",
    "night": "Night",
    "unknown": "Unknown",
}
COLOR_MAP = {
    "Safe": "#59d95f",
    "Moderate": "#f4a825",
    "Dangerous": "#ff7f32",
    "Avoid": "#ff3b5f",
}
GLOW_MAP = {
    "Safe": "rgba(89, 217, 95, 0.55)",
    "Moderate": "rgba(244, 168, 37, 0.55)",
    "Dangerous": "rgba(255, 127, 50, 0.55)",
    "Avoid": "rgba(255, 59, 95, 0.55)",
}


def marker_size(accident_count: int) -> int:
    return 14


def mode_or_unknown(series: pd.Series) -> str:
    valid = series.dropna().astype(str)
    if valid.empty:
        return "Unknown"
    modes = valid.mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def danger_level_from_score(score: float) -> str:
    if score >= 8:
        return "Safe"
    if score >= 6:
        return "Moderate"
    if score >= 4:
        return "Dangerous"
    return "Avoid"


def safe_speed_from_level(level: str) -> int:
    mapping = {"Safe": 80, "Moderate": 60, "Dangerous": 40, "Avoid": 20}
    return mapping[level]


@st.cache_data
def load_points() -> pd.DataFrame:
    df = pd.read_csv(ACCIDENTS_PATH, low_memory=False)
    df = df.loc[df["cluster_id"] != -1].copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["state"] = (
        df.get("state", pd.Series(index=df.index, dtype="object"))
        .fillna(df.get("local_authority_highway", pd.Series(index=df.index, dtype="object")))
        .fillna(df.get("local_authority_district", pd.Series(index=df.index, dtype="object")))
        .fillna("Unknown")
        .astype(str)
    )
    df["time_of_day"] = df.get("time_of_day", "unknown").astype(str).str.lower()
    df["severity_bucket"] = df.get("severity_bucket", "unknown").astype(str).str.lower()
    df["weather_label"] = df.get("weather_label", "Unknown").fillna("Unknown").astype(str)
    df["road_type_label"] = df.get("road_type_label", "Unknown").fillna("Unknown").astype(str)
    df["derived_cause"] = df.get("derived_cause", "unknown").fillna("unknown").astype(str)
    return df.dropna(subset=["latitude", "longitude"]).copy()


def summarize_clusters(points: pd.DataFrame) -> pd.DataFrame:
    if points.empty:
        return pd.DataFrame(
            columns=[
                "cluster_id",
                "accident_count",
                "fatal_accidents",
                "serious_accidents",
                "slight_accidents",
                "centroid_latitude",
                "centroid_longitude",
                "most_common_weather_condition",
                "most_common_road_type",
                "peak_accident_time",
                "most_common_state",
                "most_common_cause",
                "severity_breakdown",
                "safety_score",
                "danger_level",
                "safe_speed",
            ]
        )

    clusters = (
        points.groupby("cluster_id", as_index=False)
        .agg(
            accident_count=("cluster_id", "size"),
            fatal_accidents=("severity_bucket", lambda s: int((s == "fatal").sum())),
            serious_accidents=("severity_bucket", lambda s: int((s == "serious").sum())),
            slight_accidents=("severity_bucket", lambda s: int((s == "slight").sum())),
            centroid_latitude=("latitude", "mean"),
            centroid_longitude=("longitude", "mean"),
            most_common_weather_condition=("weather_label", mode_or_unknown),
            most_common_road_type=("road_type_label", mode_or_unknown),
            peak_accident_time=("time_of_day", mode_or_unknown),
            most_common_state=("state", mode_or_unknown),
            most_common_cause=("derived_cause", mode_or_unknown),
        )
    )

    clusters["severity_breakdown"] = (
        "Fatal: "
        + clusters["fatal_accidents"].astype(str)
        + ", Serious: "
        + clusters["serious_accidents"].astype(str)
        + ", Slight: "
        + clusters["slight_accidents"].astype(str)
    )
    clusters["safety_score"] = (
        10
        - clusters["fatal_accidents"] * 0.5
        - clusters["serious_accidents"] * 0.2
        - clusters["slight_accidents"] * 0.05
        - clusters["peak_accident_time"].eq("night").astype(int)
    ).clip(lower=0, upper=10).round(2)
    clusters["danger_level"] = clusters["safety_score"].apply(danger_level_from_score)
    clusters["safe_speed"] = clusters["danger_level"].apply(safe_speed_from_level)
    return clusters


def build_hotspot_icon(row: pd.Series) -> DivIcon:
    level = row["danger_level"]
    color = COLOR_MAP.get(level, "#7c8aac")
    glow = GLOW_MAP.get(level, "rgba(124, 138, 172, 0.55)")
    size = 14
    html = f"""
    <div style="
        width: {size}px; height: {size}px; border-radius: 999px;
        background: {color};
        border: 2px solid rgba(255,255,255,0.7);
        box-shadow: 0 0 6px {glow};
    "></div>
    """
    return DivIcon(html=html, icon_size=(size, size), icon_anchor=(size // 2, size // 2))


def build_map(cluster_rows: pd.DataFrame, points: pd.DataFrame) -> folium.Map:
    accident_map = folium.Map(location=[22.8, 79.2], zoom_start=5, tiles=None, control_scale=False)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(accident_map)
    folium.TileLayer("CartoDB positron", name="Light Map").add_to(accident_map)
    folium.TileLayer("CartoDB dark_matter", name="Dark Map", show=True).add_to(accident_map)

    summary_lookup = cluster_rows.set_index("cluster_id") if not cluster_rows.empty else pd.DataFrame()
    valid_cluster_ids = set(cluster_rows["cluster_id"].tolist()) if not cluster_rows.empty else set()

    # Sample max 5000 points proportionally per cluster for fast rendering
    MAX_POINTS = 5000
    plot_points = points[points["cluster_id"].isin(valid_cluster_ids)].copy()
    if len(plot_points) > MAX_POINTS:
        plot_points = (
            plot_points.groupby("cluster_id", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), max(1, int(MAX_POINTS * len(g) / len(plot_points)))), random_state=42))
        ).reset_index(drop=True)

    marker_cluster_layer = MarkerCluster(
        name="Road Safety Hotspots",
        options={"chunkedLoading": True, "chunkInterval": 100, "chunkDelay": 50},
    ).add_to(accident_map)

    for _, pt in plot_points.iterrows():
        cid = pt["cluster_id"]
        if cid not in summary_lookup.index:
            continue
        row = summary_lookup.loc[cid]
        popup_html = f"""
        <div style="width:240px; font-family:Arial,sans-serif; font-size:13px; line-height:1.7;">
            <div style="font-size:14px; font-weight:700; margin-bottom:6px; color:#1a1a2e;">Cluster #{cid}</div>
            <b>Danger level:</b> {row['danger_level']}<br>
            <b>Safety score:</b> {row['safety_score']}/10<br>
            <b>Recommended speed:</b> {row['safe_speed']} kmph<br>
            <b>Fatal:</b> {row['fatal_accidents']} &nbsp;<b>Serious:</b> {row['serious_accidents']} &nbsp;<b>Slight:</b> {row['slight_accidents']}<br>
            <b>Weather:</b> {row['most_common_weather_condition']}<br>
            <b>Road type:</b> {row['most_common_road_type']}<br>
            <b>Peak time:</b> {TIME_LABELS.get(str(row['peak_accident_time']).lower(), str(row['peak_accident_time']).title())}
        </div>
        """
        folium.Marker(
            location=[pt["latitude"], pt["longitude"]],
            icon=build_hotspot_icon(row),
            tooltip=f"{row['most_common_state']} | {row['danger_level']}",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(marker_cluster_layer)

    overlay_html = """
    <style>
        .leaflet-control-layers { display: none !important; }
        .leaflet-control-attribution { display: none !important; }
        .leaflet-control-zoom { display: none !important; }
        #custom-fs-btn {
            position: fixed; top: 10px; right: 12px;
            width: 34px; height: 34px; z-index: 99999;
            background: rgba(13,18,32,0.92);
            border: 1px solid rgba(139,92,246,0.3);
            border-radius: 8px; cursor: pointer;
            color: #e7ecff; font-size: 16px;
            display: flex; align-items: center; justify-content: center;
            backdrop-filter: blur(12px);
            transition: background 0.18s;
        }
        #custom-fs-btn:hover { background: rgba(124,58,237,0.35); }
        .map-style-btn {
            display: flex; align-items: center; gap: 10px;
            padding: 8px 10px; border-radius: 10px;
            cursor: pointer; margin-bottom: 6px;
            color: #95a3c7; font-size: 13px;
            transition: background 0.18s, color 0.18s;
            user-select: none;
        }
        .map-style-btn:hover { background: rgba(255,255,255,0.07); color: #e7ecff; }
        .map-style-btn.active { background: rgba(124,58,237,0.18); color: #e7ecff; }
        .map-style-btn .dot {
            width: 10px; height: 10px; border-radius: 999px;
            border: 1px solid #6b7db3; flex-shrink: 0;
            transition: background 0.18s, border-color 0.18s;
        }
        .map-style-btn.active .dot {
            background: #7c3aed; border-color: #9b7bff;
            box-shadow: 0 0 0 3px rgba(124,58,237,0.25);
        }
    </style>

    <div id="map-style-panel" style="
        position: fixed; top: 56px; right: 12px;
        width: 200px; z-index: 9999;
        background: rgba(13, 18, 32, 0.92);
        border: 1px solid rgba(139, 92, 246, 0.22);
        border-radius: 16px; padding: 14px 12px;
        color: #e7ecff;
        box-shadow: 0 12px 32px rgba(0,0,0,0.45);
        backdrop-filter: blur(14px);
        font-family: Arial, sans-serif;
    ">
        <div style="font-size:12px; font-weight:700; color:#7c89a8; letter-spacing:0.08em; margin-bottom:10px; text-transform:uppercase;">Map Style</div>
        <div class="map-style-btn active" id="btn-osm" onclick="switchLayer('OpenStreetMap')">
            <span class="dot"></span> OpenStreetMap
        </div>
        <div class="map-style-btn" id="btn-light" onclick="switchLayer('Light Map')">
            <span class="dot"></span> Light Map
        </div>
        <div class="map-style-btn" id="btn-dark" onclick="switchLayer('Dark Map')">
            <span class="dot"></span> Dark Map
        </div>
    </div>
    <button id="custom-fs-btn" title="Fullscreen" onclick="toggleFullscreen()">⛶</button>

    <script>
    function toggleFullscreen() {
        var el = document.documentElement;
        if (!document.fullscreenElement) {
            if (el.requestFullscreen) el.requestFullscreen();
            else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
            document.getElementById('custom-fs-btn').textContent = '✕';
        } else {
            if (document.exitFullscreen) document.exitFullscreen();
            else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
            document.getElementById('custom-fs-btn').textContent = '⛶';
        }
    }
    document.addEventListener('fullscreenchange', function() {
        if (!document.fullscreenElement)
            document.getElementById('custom-fs-btn').textContent = '⛶';
    });
    function switchLayer(name) {
        var map = window._leaflet_map || (function(){
            var maps = [];
            for (var k in window) {
                try { if (window[k] && window[k]._leaflet_id) maps.push(window[k]); } catch(e){}
            }
            return maps[0];
        })();
        if (!map) {
            setTimeout(function(){ switchLayer(name); }, 300);
            return;
        }
        window._leaflet_map = map;
        map.eachLayer(function(layer) {
            if (layer._url || (layer.options && layer.options.name)) {
                map.removeLayer(layer);
            }
        });
        var tiles = {
            'OpenStreetMap': 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
            'Light Map': 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
            'Dark Map': 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png'
        };
        L.tileLayer(tiles[name], {maxZoom: 19}).addTo(map);
        ['btn-osm','btn-light','btn-dark'].forEach(function(id){ document.getElementById(id).classList.remove('active'); });
        var idMap = {'OpenStreetMap':'btn-osm','Light Map':'btn-light','Dark Map':'btn-dark'};
        document.getElementById(idMap[name]).classList.add('active');
    }
    </script>
    """
    accident_map.get_root().html.add_child(Element(overlay_html))

    MiniMap(toggle_display=True, position="bottomright").add_to(accident_map)
    folium.LayerControl(collapsed=False).add_to(accident_map)
    return accident_map


def summary_metrics(cluster_rows: pd.DataFrame) -> dict[str, str]:
    avg_score = round(float(cluster_rows["safety_score"].mean()), 1) if not cluster_rows.empty else 0.0
    return {
        "Avg safety score": f"{avg_score}/10",
    }


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
            :root {
                --bg: #07101e;
                --panel: rgba(12, 19, 36, 0.9);
                --panel-soft: rgba(16, 24, 44, 0.75);
                --border: rgba(120, 90, 255, 0.14);
                --text: #edf2ff;
                --muted: #8a99c0;
                --accent: #7c3aed;
            }
            * { font-family: 'Inter', sans-serif !important; }
            /* Hide black header bar, deploy button, hamburger */
            header[data-testid="stHeader"] { display: none !important; }
            [data-testid="stDecoration"] { display: none !important; }
            #MainMenu { display: none !important; }
            /* Hide toolbar items except the status/spinner */
            [data-testid="stToolbar"] > *:not([data-testid="stStatusWidget"]) { display: none !important; }
            /* Float the status widget clearly in top-right above everything */
            [data-testid="stToolbar"] {
                position: fixed !important;
                top: 10px !important;
                right: 16px !important;
                z-index: 99999 !important;
                background: transparent !important;
                pointer-events: none;
            }
            [data-testid="stStatusWidget"] {
                pointer-events: all;
                background: rgba(12, 19, 36, 0.92) !important;
                border: 1px solid rgba(120, 90, 255, 0.25) !important;
                border-radius: 10px !important;
                padding: 4px 10px !important;
                backdrop-filter: blur(12px) !important;
                color: #edf2ff !important;
            }
            .stApp {
                background: linear-gradient(135deg, #07101e 0%, #0b1628 60%, #0e0b22 100%);
                color: var(--text);
            }
            .block-container { max-width: 1440px; padding-top: 0.5rem; padding-bottom: 1rem; }
            h1,h2,h3,h4,h5,h6,p,label,span,div { color: var(--text); }
            [data-testid="stSidebar"] { display: none; }
            [data-testid="stMarkdownContainer"] p { color: var(--text); }
            div[data-baseweb="select"] > div, div[data-baseweb="tag"] {
                background: rgba(10,16,32,0.95) !important;
                border-color: rgba(255,255,255,0.07) !important;
                color: white !important;
            }
            .stMultiSelect [data-baseweb="tag"] { border-radius: 8px !important; }
            .stFormSubmitButton > button {
                width: 100%; height: 44px; border: 0; border-radius: 12px;
                background: linear-gradient(90deg, #5b2dee 0%, #8b5cf6 100%);
                color: white; font-weight: 700;
                box-shadow: 0 8px 24px rgba(91,45,238,0.35);
                transition: opacity 0.2s;
            }
            .stFormSubmitButton > button:hover { border: 0; color: white; opacity: 0.88; }
            .stSelectbox label, .stMultiSelect label {
                color: var(--muted) !important; font-size: 0.88rem !important; font-weight: 600 !important;
            }
            .topbar {
                display: flex; justify-content: space-between; align-items: center;
                gap: 1rem; margin-bottom: 1rem; padding-bottom: 0.8rem;
                border-bottom: 1px solid rgba(255,255,255,0.06);
            }
            .brand { display: flex; align-items: center; gap: 0.8rem; }
            .brand-badge {
                width: 38px; height: 38px; border-radius: 11px;
                background: linear-gradient(135deg, #7c3aed, #4f46e5);
                box-shadow: 0 6px 18px rgba(85,59,231,0.4);
                display: flex; align-items: center; justify-content: center; font-size: 18px;
            }
            .brand-title { font-size: 1.05rem; font-weight: 800; line-height: 1.15; }
            .brand-subtitle { color: var(--muted); font-size: 0.78rem; margin-top: 0.12rem; }
            .card {
                background: var(--panel); border: 1px solid var(--border);
                border-radius: 18px; box-shadow: 0 8px 32px rgba(0,0,0,0.28);
                backdrop-filter: blur(16px);
            }
            .card.pad { padding: 1rem 1.1rem; }
            .filter-shell {
                background: var(--panel); border: 1px solid var(--border);
                border-radius: 18px; padding: 1rem 1.1rem;
                box-shadow: 0 8px 32px rgba(0,0,0,0.28);
                backdrop-filter: blur(16px); margin-bottom: 0.85rem;
            }
            .section-title { font-size: 1rem; font-weight: 700; margin-bottom: 0.15rem; }
            .section-subtitle { color: var(--muted); font-size: 0.82rem; margin-bottom: 0.8rem; }
            .metric-card {
                background: var(--panel-soft); border: 1px solid rgba(255,255,255,0.06);
                border-radius: 14px; padding: 0.85rem 1rem; min-height: 80px;
            }
            .metric-label { font-size: 0.8rem; color: var(--muted); margin-bottom: 0.4rem; }
            .metric-value { font-size: 1.25rem; font-weight: 800; line-height: 1; }
            .legend-list { display: grid; gap: 0.6rem; }
            .legend-row { display: flex; align-items: center; justify-content: space-between; gap: 0.6rem; }
            .legend-left { display: flex; align-items: center; gap: 0.6rem; color: #dfe6fb; font-size: 0.88rem; }
            .legend-dot { width: 10px; height: 10px; border-radius: 999px; }
            .legend-count {
                padding: 0.15rem 0.45rem; border-radius: 7px; text-align: center;
                background: rgba(255,255,255,0.07); color: #f7f9ff; font-size: 0.82rem;
            }
            .note { color: var(--muted); font-size: 0.8rem; line-height: 1.55; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="topbar">
            <div class="brand">
                <div class="brand-badge">🛣️</div>
                <div>
                    <div class="brand-title">Road Safety Dashboard</div>
                    <div class="brand-subtitle">India Accident Risk Map · Real-time hotspot analysis</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(metrics: dict[str, str]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_legend_card(cluster_rows: pd.DataFrame) -> None:
    counts = (
        cluster_rows.groupby("danger_level")["accident_count"]
        .sum()
        .reindex(DANGER_ORDER, fill_value=0)
        .astype(int)
    )
    st.markdown('<div class="card pad">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Road Safety Level</div>', unsafe_allow_html=True)
    st.markdown('<div class="legend-list">', unsafe_allow_html=True)
    for level in DANGER_ORDER:
        st.markdown(
            f"""
            <div class="legend-row">
                <div class="legend-left">
                    <span class="legend-dot" style="background:{COLOR_MAP[level]}; box-shadow: 0 0 14px {GLOW_MAP[level]};"></span>
                    {level}
                </div>
                <div class="legend-count">{counts[level]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div></div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Road Safety Dashboard", layout="wide")
    inject_styles()
    render_header()

    points = load_points()

    states = ["All"] + sorted(points["state"].dropna().unique().tolist())

    left_col, right_col = st.columns([0.95, 2.9], gap="large")

    with left_col:
        st.markdown(
            """
            <div class="filter-shell">
                <div class="section-title">Filters</div>
                <div class="section-subtitle">Refine by region, severity &amp; time.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("filters_form", border=False):
            selected_state = st.selectbox("State", states, index=0)
            selected_danger_levels = st.multiselect("Danger level", options=DANGER_ORDER, default=DANGER_ORDER)
            selected_time = st.selectbox("Time of day", TIME_OPTIONS, index=0)
            submitted = st.form_submit_button("Apply Filters")

        if not submitted and "selected_state" not in st.session_state:
            st.session_state["selected_state"] = "All"
            st.session_state["selected_danger_levels"] = DANGER_ORDER
            st.session_state["selected_time"] = "All"

        if submitted:
            st.session_state["selected_state"] = selected_state
            st.session_state["selected_danger_levels"] = selected_danger_levels
            st.session_state["selected_time"] = selected_time

        selected_state = st.session_state.get("selected_state", "All")
        selected_danger_levels = st.session_state.get("selected_danger_levels", DANGER_ORDER)
        selected_time = st.session_state.get("selected_time", "All")

        filtered_points = points.copy()
        if selected_state != "All":
            filtered_points = filtered_points[filtered_points["state"] == selected_state]
        if selected_time != "All":
            filtered_points = filtered_points[filtered_points["time_of_day"] == selected_time.lower()]

        cluster_rows = summarize_clusters(filtered_points)
        if selected_danger_levels:
            cluster_rows = cluster_rows[cluster_rows["danger_level"].isin(selected_danger_levels)]
        else:
            cluster_rows = cluster_rows.iloc[0:0]

        st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)
        render_legend_card(cluster_rows)

        st.markdown(
            """
            <div class="card pad" style="margin-top:0.75rem;">
                <div class="note" style="color:#6b7db3; font-size:0.78rem;">
                    ℹ️ State field uses closest available regional label from accident records.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        metrics = summary_metrics(cluster_rows)
        render_metric_cards(metrics)
        st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

        # Pre-filter points to only include danger-level-filtered clusters
        valid_map_ids = set(cluster_rows["cluster_id"].tolist()) if not cluster_rows.empty else set()
        map_points = filtered_points[filtered_points["cluster_id"].isin(valid_map_ids)]

        accident_map = build_map(cluster_rows, map_points)
        map_html = accident_map._repr_html_()
        components.html(map_html, height=700)


if __name__ == "__main__":
    main()
