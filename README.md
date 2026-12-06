# Accident Pattern Analysis

An interactive Flask application for exploring historical road-accident patterns, identifying geographic hotspots, estimating route exposure, and presenting safety insights for government authorities and public travellers.

> **Scope:** This is an analytical and educational decision-support tool. Historical risk scores are not guarantees of current road conditions or individual safety.

## Project overview

The application combines a historical accident dataset, a trained machine-learning classifier, GIS visualizations, clustering, route services, and browser-based location alerts in one web interface. It provides separate workflows for authority-level analysis and traveller-oriented route awareness.

## Problem statement

Road-safety information is difficult to interpret across cities, causes, severity levels, weather, road types, and time periods. This project turns structured accident records into maps, summaries, recommendations, hotspot indicators, and route-exposure comparisons.

## Objectives

- Summarize accident patterns by city, cause, severity, time, and environmental conditions.
- Help authorities inspect hotspots and generate data-supported preventive suggestions.
- Help travellers compare route alternatives using historical accident-coordinate exposure.
- Demonstrate an end-to-end Python, Flask, machine-learning, and GIS workflow.

## Key features

- Flask web application with responsive HTML dashboards.
- Historical accident filtering, summary KPIs, and charts.
- Government Authority dashboard with city/cause recommendations.
- Public Traveller dashboard with city-centered maps and route selection.
- Random Forest accident-severity classifier with persisted preprocessing pipeline.
- DBSCAN geographic hotspot detection with a city-level fallback.
- Folium maps, marker clustering, heatmaps, and route overlays.
- OSRM route alternatives and historical-exposure ranking.
- Browser geolocation, nearest-accident checks, and browser speech alerts.

## Government Authority Dashboard

The `/government` view supports authority-oriented analysis. Users can filter historical records, review summary indicators, inspect city and cause patterns, view maps and hotspots, and select a city or accident cause to generate recommendations from the selected historical records.

## Public Traveller Dashboard

The `/public-traveller` view starts with city selection, centers the map on the selected city, and allows a destination to be chosen from the map. It displays route alternatives and historical accident exposure for comparative route awareness.

## Machine Learning methodology

`train_model.py` cleans and engineers the dataset and trains a scikit-learn `Pipeline` containing a `ColumnTransformer` with one-hot encoding for categorical features, numeric feature passthrough, and a balanced `RandomForestClassifier` with 200 trees, maximum depth 12, minimum leaf size 5, and `random_state=42`.

The target is `accident_severity` with the classes `fatal`, `major`, and `minor`. A stratified 80/20 train/test split is used. The trained pipeline is saved as `model/accident_model.pkl`; metadata is saved as JSON and pickle.

## GIS and DBSCAN hotspot detection

Valid latitude/longitude records are used for map layers and clustering. DBSCAN identifies dense geographic groups without requiring a predetermined number of clusters. When a city lacks enough usable points, the application uses a city-level fallback.

## Route risk assessment

The application requests driving route alternatives from OSRM. Each route is compared against historical accident coordinates, and routes are ranked using historical coordinate exposure. This does not represent live traffic, closures, weather, or guaranteed safety.

## Live GPS tracking and voice alerts

The traveller interface can use browser geolocation to find the nearest historical accident location. It provides distance-based alerts at approximately 5 km, 2 km, and 1 km thresholds and uses browser speech synthesis for voice warnings. Location access requires user permission.

## Technology stack

- Python 3.11+ recommended
- Flask, pandas, NumPy, scikit-learn, joblib
- Folium, Plotly, Requests, and OSRM
- HTML, CSS, JavaScript, Bootstrap, and browser APIs

## Project folder structure

```text
.
├── app_web.py
├── train_model.py
├── requirements.txt
├── requirements_web.txt
├── README.md
├── data/accident_data.csv
├── model/accident_model.pkl
├── model/model_metadata.json
├── model/model_metadata.pkl
├── templates/{government.html,index.html,public_traveller.html}
└── utils/{gis_utils.py,hotspot.py,preprocessing.py,recommendations.py,risk_analysis.py,safety_assistant.py}
```

## Installation and execution

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements_web.txt
python app_web.py
```

Open `http://127.0.0.1:5000`. The application loads the included dataset and model from `data/` and `model/`.

To retrain the model:

```bash
python train_model.py
```

### Local dataset and model prerequisites

The repository intentionally excludes `data/accident_data.csv` and trained pickle artifacts under `model/` until their provenance, privacy status, and redistribution rights are confirmed. These files remain available in the local working directory when present, but are not part of the Git history.

To run the application from a clean clone, provide a locally approved dataset at `data/accident_data.csv` with the following columns:

```text
accident_id, city, state, latitude, longitude, date, time, hour,
day_of_week, is_weekend, road_type, lanes, traffic_signal, weather,
visibility, temperature, traffic_density, cause, accident_severity,
vehicles_involved, casualties, is_peak_hour, festival, risk_score
```

Then run `python train_model.py` from the project root. The script writes `model/accident_model.pkl`, `model/model_metadata.pkl`, and `model/model_metadata.json`. The application expects the trained pipeline at `model/accident_model.pkl` and metadata at `model/model_metadata.pkl`. Do not commit these artifacts until their public redistribution eligibility has been confirmed.

The broader `requirements.txt` additionally includes Streamlit for compatibility with the legacy workflow referenced in the existing project notes. No Streamlit entrypoint is present in this project snapshot.

## Model evaluation metrics

The checked-in metadata reports these held-out test metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.4346 |
| Macro precision | 0.3278 |
| Macro recall | 0.3277 |
| Macro F1 | 0.3251 |

These values come from `model/model_metadata.json`. They indicate modest predictive performance and are not production-grade safety guarantees.

## Dataset information

The included CSV contains 20,001 records with accident IDs, cities, states, latitude/longitude, date/time, road type, lanes, traffic signals, weather, visibility, temperature, traffic density, cause, severity, vehicles involved, casualties, festival, and risk-related fields. The observed date range is 2022-01-01 through 2026-08-10.

The local project documentation does not identify the dataset source, collection method, author, or license. No source or license is claimed here. Confirm provenance, redistribution rights, and whether coordinates represent real incidents before publishing. If records are real, consider reducing geographic precision or replacing them with an approved anonymized release.

## Limitations

- Historical data does not represent live traffic, road works, weather, or closures.
- Reported model metrics are modest and may not generalize beyond this dataset.
- Dataset provenance and licensing are undocumented in the current project.
- Exact coordinates may create privacy or safety concerns if records are real.
- OSRM results depend on an external service.
- GPS and speech alerts depend on browser permissions and device support.
- Pickle files should only be loaded from trusted sources.
- The application has no authentication or authorization layer.

## Future enhancements

- Establish a verifiable dataset source and license.
- Add automated validation, tests, and continuous integration.
- Evaluate calibration, class imbalance, stronger baselines, and temporal validation.
- Add live traffic, weather, closures, and road-network features where permitted.
- Add authentication, rate limiting, audit logging, and secure deployment configuration.
- Publish a data dictionary and reproducible training manifest.
- Add privacy-preserving spatial aggregation and configurable coordinate precision.

## License and contribution status

No project license has been assigned because dataset provenance and redistribution rights are undocumented. Add a license only after confirming that the code, data, and model artifacts can legally be redistributed under the selected terms.
