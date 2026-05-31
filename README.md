# India Road Accident Hotspot Explorer

This project cleans and clusters road accident records, scores hotspot safety, and displays the results in an interactive Streamlit dashboard. The app lets you filter accident points by state-like region, danger level, and time of day, then view the matching locations on a Folium map with cluster safety details in each popup.

## Files

- `app.py`: Streamlit dashboard
- `india_accident_map.html`: saved standalone accident map
- `clustered_accidents.csv`: accident points with `cluster_id`
- `cluster_scores.csv`: hotspot safety scores and recommended speeds

## Install requirements

From the project root, install the dependencies with:

```bash
pip install -r roadaccident/requirements.txt
```

## Run the app

Start the Streamlit app with:

```bash
streamlit run roadaccident/app.py
```

Then open the local URL shown by Streamlit in your browser.

## Notes

- The dataset does not include a true state column, so the sidebar State filter uses `local_authority_highway` as the closest available field.
- Noise points without a hotspot cluster are still shown on the map with fallback popup values so the app remains stable when filters include them.
