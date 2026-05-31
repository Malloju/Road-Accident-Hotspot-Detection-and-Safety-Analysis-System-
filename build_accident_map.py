from pathlib import Path

import folium
import pandas as pd
from folium.plugins import Fullscreen, MarkerCluster, MiniMap


COLOR_MAP = {
    "Safe": "green",
    "Moderate": "#d6b500",
    "Dangerous": "orange",
    "Avoid": "red",
}


def marker_radius(accident_count: int) -> float:
    return min(20, 5 + accident_count / 5)


def popup_html(row: pd.Series) -> str:
    return f"""
    <div style="width: 260px;">
        <b>Cluster ID:</b> {row['cluster_id']}<br>
        <b>Total accidents:</b> {row['accident_count']}<br>
        <b>Fatal accidents:</b> {row['fatal_accidents']}<br>
        <b>Safety score:</b> {row['safety_score']}/10<br>
        <b>Danger level:</b> {row['danger_level']}<br>
        <b>Recommended speed:</b> {row['safe_speed']} kmph<br>
        <b>Severity breakdown:</b> {row['severity_breakdown']}<br>
        <b>Weather condition:</b> {row['most_common_weather_condition']}<br>
        <b>Road type:</b> {row['most_common_road_type']}<br>
        <b>Peak accident time:</b> {str(row['peak_accident_time']).title()}
    </div>
    """


def add_legend(accident_map: folium.Map) -> None:
    legend_html = """
    <div style="
        position: fixed;
        bottom: 35px;
        left: 35px;
        width: 220px;
        z-index: 9999;
        font-size: 14px;
        background: rgba(255, 255, 255, 0.92);
        border: 2px solid #333;
        border-radius: 8px;
        padding: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    ">
        <b>Road Safety Level</b><br>
        <div><span style="color:green; font-size:18px;">&#9679;</span> Safe</div>
        <div><span style="color:#d6b500; font-size:18px;">&#9679;</span> Moderate</div>
        <div><span style="color:orange; font-size:18px;">&#9679;</span> Dangerous</div>
        <div><span style="color:red; font-size:18px;">&#9679;</span> Avoid</div>
    </div>
    """
    accident_map.get_root().html.add_child(folium.Element(legend_html))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    scores_path = base_dir / "cluster_scores.csv"
    output_path = base_dir / "india_accident_map.html"

    scores = pd.read_csv(scores_path, low_memory=False)

    accident_map = folium.Map(location=[20.5, 78.9], zoom_start=5, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(accident_map)
    folium.TileLayer("CartoDB positron", name="Light Map").add_to(accident_map)
    folium.TileLayer("CartoDB dark_matter", name="Dark Map").add_to(accident_map)

    marker_cluster = MarkerCluster(name="Road Safety Hotspots").add_to(accident_map)

    for _, row in scores.iterrows():
        color = COLOR_MAP.get(row["danger_level"], "blue")
        folium.CircleMarker(
            location=[row["centroid_latitude"], row["centroid_longitude"]],
            radius=marker_radius(int(row["accident_count"])),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=1.5,
            tooltip="Click to view road safety details",
            popup=folium.Popup(popup_html(row), max_width=320),
        ).add_to(marker_cluster)

    Fullscreen(position="topright", title="Fullscreen", title_cancel="Exit fullscreen").add_to(accident_map)
    MiniMap(toggle_display=True, position="bottomright").add_to(accident_map)
    folium.LayerControl(collapsed=False).add_to(accident_map)
    add_legend(accident_map)
    accident_map.save(output_path)

    counts = scores["danger_level"].value_counts().reindex(
        ["Safe", "Moderate", "Dangerous", "Avoid"], fill_value=0
    )
    print(f"Map saved to: {output_path}")
    print(f"Hotspot markers rendered: {len(scores)}")
    print(f"Safe: {int(counts['Safe'])}")
    print(f"Moderate: {int(counts['Moderate'])}")
    print(f"Dangerous: {int(counts['Dangerous'])}")
    print(f"Avoid: {int(counts['Avoid'])}")


if __name__ == "__main__":
    main()
