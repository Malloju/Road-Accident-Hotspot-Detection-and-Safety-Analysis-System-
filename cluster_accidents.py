from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


DBSCAN_EPS = 0.03
DBSCAN_MIN_SAMPLES = 3
GRID_CELL_SIZE = 0.01

WEATHER_LABELS = {
    "1.0": "Fine no high winds",
    "2.0": "Raining no high winds",
    "3.0": "Snowing no high winds",
    "4.0": "Fine high winds",
    "5.0": "Raining high winds",
    "6.0": "Snowing high winds",
    "7.0": "Fog or mist",
    "8.0": "Other",
    "9.0": "Unknown",
    "-1.0": "Data missing",
}

ROAD_TYPE_LABELS = {
    "1.0": "Roundabout",
    "2.0": "One way street",
    "3.0": "Dual carriageway",
    "6.0": "Single carriageway",
    "7.0": "Slip road",
    "9.0": "Unknown",
    "12.0": "One way street or slip road",
    "-1.0": "Data missing",
}


def mode_or_unknown(series: pd.Series) -> str:
    valid = series.dropna().astype(str)
    if valid.empty:
        return "Unknown"
    modes = valid.mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def severity_bucket(value: object) -> str:
    text = str(value)
    if text in {"1", "1.0"}:
        return "fatal"
    if text in {"2", "2.0"}:
        return "serious"
    if text in {"3", "3.0"}:
        return "slight"
    return "unknown"


def time_of_day(value: object) -> str:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return "unknown"

    hour = timestamp.hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    return "night"


def danger_level_from_score(score: float) -> str:
    if score >= 8:
        return "Safe"
    if score >= 6:
        return "Moderate"
    if score >= 4:
        return "Dangerous"
    return "Avoid"


def safe_speed_from_level(level: str) -> int:
    mapping = {
        "Safe": 80,
        "Moderate": 60,
        "Dangerous": 40,
        "Avoid": 20,
    }
    return mapping[level]


def derive_cause(row: pd.Series) -> str:
    checks = [
        ("carriageway_hazards", {"0.0", "-1.0"}),
        ("special_conditions_at_site", {"0.0", "-1.0"}),
        ("road_surface_conditions", {"1.0", "-1.0"}),
        ("weather_conditions", {"1.0", "-1.0"}),
        ("junction_detail", {"0.0", "-1.0"}),
        ("junction_control", {"-1.0"}),
    ]

    for column, default_values in checks:
        if column not in row.index:
            continue
        value = str(row[column])
        if value not in default_values and value != "nan":
            return f"{column}_{value}"

    return "normal_conditions"


def build_cluster_ids(df: pd.DataFrame) -> pd.DataFrame:
    labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(
        df[["latitude", "longitude"]]
    )
    df["dbscan_cluster"] = labels

    dense_mask = df["dbscan_cluster"] != -1
    df.loc[dense_mask, "lat_bin"] = np.floor(df.loc[dense_mask, "latitude"] / GRID_CELL_SIZE).astype("Int64")
    df.loc[dense_mask, "lon_bin"] = np.floor(df.loc[dense_mask, "longitude"] / GRID_CELL_SIZE).astype("Int64")
    df.loc[dense_mask, "cluster_key"] = (
        df.loc[dense_mask, "dbscan_cluster"].astype(str)
        + "_"
        + df.loc[dense_mask, "lat_bin"].astype(str)
        + "_"
        + df.loc[dense_mask, "lon_bin"].astype(str)
    )
    df.loc[~dense_mask, "cluster_key"] = "noise_" + df.loc[~dense_mask].index.astype(str)

    cell_counts = df.loc[dense_mask, "cluster_key"].value_counts()
    undersized_keys = cell_counts[cell_counts < DBSCAN_MIN_SAMPLES].index
    undersized_mask = df["cluster_key"].isin(undersized_keys)
    df.loc[undersized_mask, "cluster_key"] = "noise_" + df.loc[undersized_mask].index.astype(str)

    non_noise_keys = sorted(df.loc[~df["cluster_key"].str.startswith("noise_"), "cluster_key"].unique())
    cluster_id_map = {key: idx for idx, key in enumerate(non_noise_keys)}
    df["cluster_id"] = df["cluster_key"].map(cluster_id_map).fillna(-1).astype(int)
    return df


def summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    clustered = df.loc[df["cluster_id"] != -1].copy()
    if clustered.empty:
        return pd.DataFrame()

    summary = (
        clustered.groupby("cluster_id", as_index=False)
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

    summary["severity_breakdown"] = (
        "Fatal: "
        + summary["fatal_accidents"].astype(str)
        + ", Serious: "
        + summary["serious_accidents"].astype(str)
        + ", Slight: "
        + summary["slight_accidents"].astype(str)
    )

    summary["safety_score"] = (
        10
        - summary["fatal_accidents"] * 0.5
        - summary["serious_accidents"] * 0.2
        - summary["slight_accidents"] * 0.05
        - summary["peak_accident_time"].eq("night").astype(int)
    ).clip(lower=0, upper=10).round(2)

    summary["danger_level"] = summary["safety_score"].apply(danger_level_from_score)
    summary["safe_speed"] = summary["danger_level"].apply(safe_speed_from_level)

    return summary.sort_values(["danger_level", "accident_count", "cluster_id"], ascending=[True, False, True])


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "cleaned_accidents.csv"
    clustered_output_path = base_dir / "clustered_accidents.csv"
    scores_output_path = base_dir / "cluster_scores.csv"

    df = pd.read_csv(input_path, low_memory=False)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"]).copy()

    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")

    df["time_of_day"] = df["time"].apply(time_of_day)
    df["severity_bucket"] = df["accident_severity"].apply(severity_bucket)
    df["weather_label"] = df["weather_conditions"].astype(str).map(WEATHER_LABELS).fillna("Unknown")
    df["road_type_label"] = df["road_type"].astype(str).map(ROAD_TYPE_LABELS).fillna("Unknown")
    df["state"] = (
        df.get("local_authority_highway", pd.Series(index=df.index, dtype="object"))
        .fillna(df.get("local_authority_district", pd.Series(index=df.index, dtype="object")))
        .fillna("Unknown")
        .astype(str)
    )
    df["derived_cause"] = df.apply(derive_cause, axis=1)

    df = build_cluster_ids(df)
    scores = summarize_clusters(df)

    df.to_csv(clustered_output_path, index=False)
    scores.to_csv(scores_output_path, index=False)

    danger_counts = scores["danger_level"].value_counts().reindex(
        ["Safe", "Moderate", "Dangerous", "Avoid"], fill_value=0
    )
    noise_points = int((df["cluster_id"] == -1).sum())

    print(f"Input file: {input_path}")
    print(f"Clustered output: {clustered_output_path}")
    print(f"Scores output: {scores_output_path}")
    print(f"DBSCAN eps used: {DBSCAN_EPS}")
    print(f"DBSCAN min_samples used: {DBSCAN_MIN_SAMPLES}")
    print(f"Hotspot zones created: {len(scores)}")
    print(f"Noise points: {noise_points}")
    print(f"Safe: {int(danger_counts['Safe'])}")
    print(f"Moderate: {int(danger_counts['Moderate'])}")
    print(f"Dangerous: {int(danger_counts['Dangerous'])}")
    print(f"Avoid: {int(danger_counts['Avoid'])}")


if __name__ == "__main__":
    main()
