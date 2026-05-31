# Viva Preparation — India Road Accident Hotspot Dashboard

---

## Section 1: Project Overview

**Q: What is the objective of your project?**
> To identify and visualize road accident hotspots across India using machine learning, and present an interactive dashboard that helps users understand road safety risk levels by location, time, and severity.

**Q: What problem does this solve?**
> Road safety authorities and travelers need a way to identify high-risk zones. Raw accident records are millions of rows of unstructured data. This project transforms that raw data into actionable hotspot zones with danger ratings and recommended speeds.

**Q: What is the end product?**
> A live Streamlit web application with an interactive Folium map where users can filter accident data by region, danger level, and time of day, and click any accident point to see the full cluster safety profile.

---

## Section 2: Dataset & Data Cleaning

**Q: What dataset did you use?**
> The UK road accident dataset (`AccidentsBig.csv`). It contains individual accident records with latitude/longitude, severity, weather conditions, road type, time, and authority/district information.

**Q: Why a UK dataset for India?**
> The dataset structure — severity, weather codes, road types, coordinates — is universal. The project applies Indian-context labeling (state, regional authority) and is designed to work with any similarly structured dataset.

**Q: What cleaning steps were applied?**
> 1. Column name standardization (lowercase, underscores)
> 2. Numeric parsing for latitude/longitude
> 3. Dropping rows with missing/zero coordinates
> 4. Parsing date and time columns into proper datetime types
> 5. Removing exact duplicate rows

**Q: Why drop rows with zero coordinates?**
> A coordinate of (0, 0) is in the middle of the ocean — it means the GPS data was missing or defaulted to zero, so those records are meaningless for mapping.

---

## Section 3: Machine Learning — DBSCAN Clustering

**Q: What ML algorithm did you use and why?**
> **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise).
> - It does **not** require specifying the number of clusters upfront (unlike K-Means)
> - It naturally identifies **noise/outlier points** (isolated accidents that don't form a hotspot)
> - It works well with **geographic point data** of arbitrary shapes

**Q: What do the DBSCAN parameters mean?**
> - `eps = 0.03` — Two points are neighbours if they are within ~0.03 degrees (≈ 3 km) of each other
> - `min_samples = 3` — A core point needs at least 3 neighbours within `eps` to form a cluster

**Q: What is a noise point in DBSCAN?**
> A point that has fewer than `min_samples` neighbours within `eps`. It doesn't belong to any cluster and is assigned `cluster_id = -1`. These are isolated, one-off accidents — not hotspots.

**Q: Why did you add a grid-cell refinement step after DBSCAN?**
> DBSCAN can create very large clusters in dense urban areas. The grid-cell step (`GRID_CELL_SIZE = 0.01`) sub-divides these large clusters into smaller cells, giving finer-grained hotspot zones.

**Q: How many clusters are typically produced?**
> This depends on the data, but generally hundreds to thousands of hotspot zones across the dataset.

**Q: What is the difference between `clustered_accidents.csv` and `cluster_scores.csv`?**
> - `clustered_accidents.csv` — Individual accident rows, each with a `cluster_id` assigned
> - `cluster_scores.csv` — One row per cluster, summarizing the safety score, danger level, centroid, weather, etc.

---

## Section 4: Safety Scoring

**Q: How is the safety score calculated?**
> ```
> score = 10
>       − (fatal_count × 0.5)
>       − (serious_count × 0.2)
>       − (slight_count × 0.05)
>       − 1 if peak time is night
> clipped between 0 and 10
> ```
> Fatal accidents are penalized the most (0.5 per accident), then serious (0.2), then slight (0.05). Night-time peak adds a -1 penalty since visibility is lower.

**Q: Why is fatal weighted 0.5 and not more?**
> To keep the score bounded at 0. A cluster with even 1 fatal accident needs several more to reach 0, allowing proportional scoring across small and large clusters.

**Q: How are danger levels assigned from scores?**
> | Score | Level |
> |---|---|
> | ≥ 8 | Safe |
> | ≥ 6 | Moderate |
> | ≥ 4 | Dangerous |
> | < 4 | Avoid |

**Q: How is the recommended speed determined?**
> It's a fixed mapping from danger level: Safe→80 kmph, Moderate→60 kmph, Dangerous→40 kmph, Avoid→20 kmph. These are conservative advisory speeds based on road safety guidelines.

---

## Section 5: Dashboard & Visualization

**Q: What framework did you use for the web app?**
> **Streamlit** — a Python-native framework that turns Python scripts into interactive web apps without needing HTML/JS knowledge for the main layout.

**Q: What library renders the map?**
> **Folium**, which is a Python wrapper for **Leaflet.js** — the most widely used open-source JavaScript mapping library.

**Q: How do the map tile layer buttons work?**
> Custom JavaScript inside the Folium HTML overlay intercepts button clicks, removes the current tile layer from the Leaflet map object, and adds a new one using `L.tileLayer()`. Three layers available: OpenStreetMap, Light (CartoDB Positron), Dark (CartoDB Dark Matter).

**Q: Why use MarkerCluster?**
> With thousands of individual accident points, rendering each as a separate marker would freeze the browser. MarkerCluster groups nearby markers into a single icon at low zoom levels, and expands them when zoomed in.

**Q: How did you optimize map loading speed?**
> - Sampled max **5,000 points** proportionally per cluster (instead of plotting all 100k+ points)
> - Enabled **chunked loading** on MarkerCluster (renders in batches: 100 markers / 50ms delay)
> - Used `@st.cache_data` to cache the CSV load so it only reads from disk once

**Q: How does the danger level filter work technically?**
> 1. The `summarize_clusters()` function produces per-cluster summaries with a computed `danger_level`
> 2. The selected danger levels filter `cluster_rows` to only matching clusters
> 3. The `cluster_id` set from those rows is used to filter the individual `map_points`
> 4. Only pre-filtered points are passed to `build_map()`, so the map only renders matching points

---

## Section 6: Feature Engineering

**Q: How is time of day derived?**
> From the accident timestamp's hour:
> - 5–12 → Morning
> - 12–18 → Afternoon
> - 18–5 → Night

**Q: How is `derived_cause` computed?**
> A heuristic function checks columns like `carriageway_hazards`, `special_conditions_at_site`, `road_surface_conditions`, `weather_conditions`, and `junction_detail`. If any of these have a non-default, non-missing value, that column+value is flagged as the likely cause.

**Q: How is the state/region determined if there's no state column?**
> The dataset uses `local_authority_highway` as the primary regional label, falling back to `local_authority_district`, then "Unknown". This is the closest available field to a state/region identifier.

---

## Section 7: Limitations & Improvements

**Q: What are the limitations of this project?**
> 1. The dataset is UK-based — coordinates fall in the UK, not India, despite the dashboard title
> 2. The safety score formula is heuristic — not validated against ground truth casualty outcomes
> 3. The state filter is approximate — uses authority labels, not true Indian state data
> 4. Sampling 5,000 points may miss rare Avoid-level clusters in large datasets

**Q: What improvements could be made?**
> 1. Replace with a real India accident dataset (NCRB or iRAD)
> 2. Add time-series analysis — show accident trends over months/years
> 3. Train a supervised model (e.g., Random Forest) on cluster features to predict danger level
> 4. Add routing — highlight safest path between two points
> 5. Add heatmap layer alongside dot markers for density visualization

---

## Section 8: Quick-Fire Technical Q&A

| Question | Answer |
|---|---|
| What does `@st.cache_data` do? | Caches the function result — skips re-execution if inputs haven't changed |
| What is `cluster_id = -1`? | Noise point — doesn't belong to any hotspot cluster |
| What does `eps` mean in DBSCAN? | Maximum distance between two points to be considered neighbours |
| Why clip safety score to [0, 10]? | Prevents negative scores from large clusters with many fatal accidents |
| What is `mode_or_unknown()`? | Returns the most frequent value in a Series, or "Unknown" if all NaN |
| What is `DivIcon` in Folium? | A custom HTML/CSS marker icon instead of the default Leaflet pin |
| What is `MarkerCluster`? | A Folium/Leaflet plugin that groups nearby markers at low zoom |
| What does `random_state=42` do in sampling? | Makes the random sample deterministic — same result every run |
