# India Road Accident Hotspot Dashboard — Project Context

## What We Built

A full-stack **interactive road safety analysis dashboard** that processes a large UK road accident dataset, applies machine learning clustering, scores danger levels, and visualizes the results on a live interactive map — all inside a Streamlit web application.

---

## Project Pipeline (Step by Step)

### Step 1 — Raw Data Cleaning (`clean_accidents.py`)
- **Input:** `AccidentsBig.csv` (raw dataset from archive)
- Standardizes all column names (lowercase, underscores, strips special chars)
- Converts `latitude` / `longitude` to numeric, drops rows with missing or zero coordinates
- Parses date and time columns into proper `datetime` types
- Removes duplicate rows
- **Output:** `cleaned_accidents.csv`

---

### Step 2 — Clustering & Scoring (`cluster_accidents.py`)
This is the core ML step.

#### DBSCAN Clustering
- Algorithm: **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise)
- Parameters: `eps=0.03` (≈ 3km radius), `min_samples=3`
- Each accident point is assigned a `cluster_id` based on geographic proximity
- Points that don't belong to any cluster are marked as **noise** (`cluster_id = -1`)
- A secondary **grid-cell refinement** step (`GRID_CELL_SIZE = 0.01`) sub-divides large DBSCAN clusters into smaller, meaningful hotspot zones

#### Feature Engineering (per accident point)
| Feature | How it's derived |
|---|---|
| `time_of_day` | From accident time: Morning (5–12), Afternoon (12–18), Night (18–5) |
| `severity_bucket` | Fatal (1), Serious (2), Slight (3) from `accident_severity` |
| `weather_label` | Mapped from numeric code (e.g., 1 → "Fine no high winds") |
| `road_type_label` | Mapped from numeric code (e.g., 3 → "Dual carriageway") |
| `state` | Derived from `local_authority_highway` or `local_authority_district` |
| `derived_cause` | Heuristic from hazard/junction/surface/weather columns |

#### Safety Score Formula (per cluster)
```
safety_score = 10
             - (fatal_accidents × 0.5)
             - (serious_accidents × 0.2)
             - (slight_accidents × 0.05)
             - (1 if peak_time == "night" else 0)
             clipped to [0, 10]
```

#### Danger Level (from score)
| Score | Danger Level | Recommended Speed |
|---|---|---|
| ≥ 8 | **Safe** | 80 kmph |
| ≥ 6 | **Moderate** | 60 kmph |
| ≥ 4 | **Dangerous** | 40 kmph |
| < 4 | **Avoid** | 20 kmph |

- **Output:** `clustered_accidents.csv` (individual points with cluster_id) and `cluster_scores.csv` (per-cluster summary)

---

### Step 3 — Interactive Dashboard (`app.py`)
Built with **Streamlit** + **Folium** (Leaflet.js maps).

#### Layout
- **Left panel:** Filters (State, Danger Level, Time of Day) + Road Safety Legend
- **Right panel:** Avg Safety Score metric card + Interactive Folium Map

#### Map Features
- **3 tile layers:** OpenStreetMap, Light Map (CartoDB Positron), Dark Map (CartoDB Dark Matter)
- **Custom JS map switcher:** Clickable buttons to switch tile layers in real-time
- **MarkerCluster:** Accident points clustered visually when zoomed out (chunked loading for performance)
- **Small dot markers (14px):** Color-coded by danger level with glow effect
- **Popup on click:** Shows Cluster ID, Danger Level, Safety Score, Recommended Speed, Fatal/Serious/Slight counts, Weather, Road Type, Peak Time
- **Custom fullscreen button:** Top-right corner, enters browser fullscreen
- **MiniMap:** Bottom-right corner overview

#### Filters
- **State filter:** Filters by regional authority label
- **Danger level multiselect:** Shows only Safe / Moderate / Dangerous / Avoid points
- **Time of day:** Filters by Morning / Afternoon / Night accidents
- Applied via Streamlit form; results cached in `st.session_state`

#### Performance Optimisations
- `@st.cache_data` on `load_points()` — CSV loaded only once
- **Max 5,000 points** sampled proportionally per cluster for fast rendering
- `chunkedLoading: True` on MarkerCluster — browser renders in batches

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| Pandas | Data loading, cleaning, aggregation |
| scikit-learn (DBSCAN) | Geospatial clustering |
| NumPy | Grid-cell binning |
| Folium | Leaflet.js interactive map |
| Streamlit | Web application framework |
| streamlit-components | Embed Folium HTML map |

---

## Key Files

| File | Description |
|---|---|
| `clean_accidents.py` | Step 1 — raw CSV cleaning |
| `cluster_accidents.py` | Step 2 — DBSCAN clustering + safety scoring |
| `app.py` | Step 3 — Streamlit dashboard |
| `cleaned_accidents.csv` | Cleaned accident records |
| `clustered_accidents.csv` | Accidents with cluster_id assigned |
| `cluster_scores.csv` | Per-cluster safety scores and danger levels |
| `requirements.txt` | Python dependencies |
