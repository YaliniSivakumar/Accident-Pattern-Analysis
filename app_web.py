import base64
import json
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.utils
from flask import Flask, jsonify, render_template, request

from utils.preprocessing import get_clean_dataset
from utils.risk_analysis import area_risk_table, summary_kpis
from utils.recommendations import recommendations_for_selection
from utils.gis_utils import (
    accident_location_map,
    heatmap,
    accident_count_cluster_map,
    route_map,
    get_route_alternatives,
    select_safest_route,
    nearest_accident_location,
    INDIA_CENTER,
)
from utils.hotspot import detect_hotspots, city_level_fallback, MIN_POINTS_FOR_DBSCAN

# ============================================================
# FLASK CONFIG
# ============================================================

app = Flask(__name__, template_folder="templates")

# ============================================================
# LOAD DATA & MODEL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "accident_data.csv"
MODEL_PATH = BASE_DIR / "model" / "accident_model.pkl"
META_PATH = BASE_DIR / "model" / "model_metadata.pkl"

df = get_clean_dataset(DATA_PATH)
if df.empty:
    print("Warning: data/accident_data.csv could not be loaded or is empty.")

model = None
meta = {}
if MODEL_PATH.exists():
    try:
        model = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            meta = joblib.load(META_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")


def plotly_figure_json(figure):
    """Serialize figures using plain JSON values understood by Plotly.js 2.x.

    Newer Plotly Python releases compact NumPy arrays into binary payloads.
    The dashboard deliberately uses Plotly.js 2.x, which does not decode those
    payloads and renders their bar values as zero.  Converting arrays to lists
    keeps the API response compatible with the browser library.
    """
    def to_plain_value(value):
        # Plotly 6 represents numeric arrays as {"dtype": ..., "bdata": ...}.
        # Decode that compact representation before it reaches Plotly.js 2.x.
        if isinstance(value, dict) and {"dtype", "bdata"}.issubset(value):
            array = np.frombuffer(
                base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"])
            )
            if "shape" in value:
                array = array.reshape(value["shape"])
            return array.tolist()
        if isinstance(value, np.ndarray):
            return [to_plain_value(item) for item in value.tolist()]
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: to_plain_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [to_plain_value(item) for item in value]
        return value

    return json.dumps(to_plain_value(figure.to_plotly_json()))

# ============================================================
# HTML ROUTING
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/government")
def government():
    return render_template("government.html")

@app.route("/public-traveller")
def public_traveller():
    return render_template("public_traveller.html")

# ============================================================
# REST APIs - HOME PAGE
# ============================================================

@app.route("/api/stats")
def api_stats():
    total_accidents = len(df)
    cities_count = df["city"].dropna().astype(str).nunique() if "city" in df.columns else 0
    states_count = df["state"].dropna().astype(str).nunique() if "state" in df.columns else 0
    fatal_count = int((df["accident_severity"].astype(str).str.lower() == "fatal").sum()) if "accident_severity" in df.columns else 0

    return jsonify({
        "total_accidents": total_accidents,
        "cities_count": cities_count,
        "states_count": states_count,
        "fatal_count": fatal_count
    })

# ============================================================
# REST APIs - GOVERNMENT AUTHORITY
# ============================================================

@app.route("/api/government/filters")
def gov_filters():
    selected_state = request.args.get("state", "All")
    
    states = ["All"] + sorted(df["state"].dropna().astype(str).unique().tolist()) if "state" in df.columns else ["All"]
    
    if selected_state == "All" or "state" not in df.columns:
        pool = df
    else:
        pool = df[df["state"].astype(str) == selected_state]
        
    cities = ["All"] + sorted(pool["city"].dropna().astype(str).unique().tolist()) if "city" in pool.columns else ["All"]
    causes = ["All"] + sorted(df["cause"].dropna().astype(str).unique().tolist()) if "cause" in df.columns else ["All"]
    severities = ["All"] + sorted(df["accident_severity"].dropna().astype(str).unique().tolist()) if "accident_severity" in df.columns else ["All"]
    weathers = ["All"] + sorted(df["weather"].dropna().astype(str).unique().tolist()) if "weather" in df.columns else ["All"]

    return jsonify({
        "states": states,
        "cities": cities,
        "causes": causes,
        "severities": severities,
        "weathers": weathers
    })

def filter_dataset(args):
    filtered = df.copy()
    filter_mappings = [
        ("state", args.get("state", "All")),
        ("city", args.get("city", "All")),
        ("cause", args.get("cause", "All")),
        ("accident_severity", args.get("severity", "All")),
        ("weather", args.get("weather", "All"))
    ]
    for col, val in filter_mappings:
        if val != "All" and col in filtered.columns:
            filtered = filtered[filtered[col].astype(str) == val]
    return filtered


def chatbot_reply(message, filters=None):
    """Return a concise, data-grounded answer for the SafeRoad assistant."""
    text = re.sub(r"\s+", " ", str(message or "").strip().lower())
    if not text:
        return "Ask me about accident severity, risky areas, causes, filters, or road-safety actions."

    filters = filters or {}
    selected = filter_dataset(filters)
    if selected.empty:
        return "There are no accident records for the current filters. Try selecting All or a different area."

    total = len(selected)
    severity = selected.get("accident_severity", pd.Series(dtype="string")).value_counts()
    causes = selected.get("cause", pd.Series(dtype="string")).value_counts()
    periods = selected.get("time_period", pd.Series(dtype="string")).value_counts()
    cities = area_risk_table(selected, "city") if "city" in selected.columns else pd.DataFrame()

    if re.search(r"\b(hello|hi|help)\b", text) or "what can you" in text:
        return ("I’m the SafeRoad Assistant. I can explain the dashboard, summarise the selected accident data, "
                "identify high-risk areas and causes, and suggest practical prevention measures.")

    if any(word in text for word in ("filter", "select", "dashboard", "use this")):
        return ("Use State first, then City to narrow the data. Add Cause, Severity, or Weather to investigate a pattern. "
                "The tabs show severity, area risk, causes and time, environmental factors, hotspots, and ML prediction.")

    if any(word in text for word in ("risk", "danger", "hotspot", "area", "city", "place")):
        if cities.empty:
            return "I do not have enough city information to rank risk areas for the current selection."
        ranked = cities.copy()
        ranked["avg_risk_score"] = ranked["avg_risk_score"].fillna(0)
        top = ranked.sort_values(["avg_risk_score", "total_accidents"], ascending=False).iloc[0]
        return (f"For the current selection ({total:,} records), {top['city']} is the highest-risk area: "
                f"average risk score {top['avg_risk_score']:.3f} across {int(top['total_accidents']):,} accidents.")

    if any(word in text for word in ("severity", "fatal", "major", "minor")):
        return (f"Severity for the current selection: {int(severity.get('minor', 0)):,} minor, "
                f"{int(severity.get('major', 0)):,} major, and {int(severity.get('fatal', 0)):,} fatal accidents.")

    if any(word in text for word in ("cause", "why", "reason")):
        if causes.empty:
            return "No accident-cause data is available for the current selection."
        cause, count = causes.index[0], int(causes.iloc[0])
        return f"The leading recorded cause is {cause}, with {count:,} of {total:,} accidents. Focus enforcement and awareness efforts on this behaviour."

    if any(word in text for word in ("time", "morning", "night", "evening", "afternoon")):
        if periods.empty:
            return "No time-of-day data is available for the current selection."
        period, count = periods.index[0], int(periods.iloc[0])
        return f"Accidents peak in the {period.lower()} ({count:,} records). Consider targeted patrols, signage, and public messaging during that period."

    if any(word in text for word in ("recommend", "prevent", "safe", "safety", "action")):
        return ("Prioritise a site safety assessment in high-risk areas, enforce the leading risk behaviour, "
                "improve lighting/signage where needed, and run targeted awareness campaigns during the peak time period.")

    return (f"The current selection contains {total:,} accident records. Ask about severity, risky areas, causes, "
            "peak time, filters, or preventive actions for a data-grounded answer.")

@app.route("/api/government/stats")
def gov_stats():
    filtered = filter_dataset(request.args)
    if filtered.empty:
        return jsonify({"empty": True})

    kpis = summary_kpis(filtered)
    if "avg_risk_score" in kpis and pd.isna(kpis["avg_risk_score"]):
        kpis["avg_risk_score"] = None

    # Severity distribution chart
    sev_json = "{}"
    if "accident_severity" in filtered.columns:
        sev = filtered["accident_severity"].value_counts().reindex(["minor", "major", "fatal"]).fillna(0).reset_index()
        sev.columns = ["severity", "count"]
        fig_sev = px.bar(
            sev,
            x="severity",
            y="count",
            text_auto=True,
            color="severity",
            color_discrete_map={"minor": "#16a34a", "major": "#f59e0b", "fatal": "#dc2626"},
            title="Accident Severity Distribution"
        )
        fig_sev.update_traces(textfont_size=12, textposition='outside')
        fig_sev.update_layout(
            showlegend=False,
            template='plotly_white',
            xaxis_title='Severity',
            yaxis_title='Accident Count',
            margin=dict(l=30, r=20, t=50, b=60)
        )
        # Return a JSON-safe Plotly figure so the frontend can render it with Plotly.newPlot.
        sev_json = plotly_figure_json(fig_sev)

    # Area Analysis Top 12 Cities Chart & Top 15 Cities Table
    area_json = "{}"
    area_table_list = []
    table = area_risk_table(filtered, "city")
    if not table.empty:
        table_clean = table.replace({np.nan: None})
        fig_area = px.bar(
            table_clean.head(12),
            x="total_accidents",
            y="city",
            orientation='h',
            text_auto=True,
            color_discrete_sequence=["#0f766e", "#14b8a6", "#34d399", "#a7f3d0"],
            title='Top Cities by Total Accidents'
        )
        fig_area.update_traces(textfont_size=11, textposition='auto')
        fig_area.update_layout(
            template='plotly_white',
            margin=dict(l=120, r=20, t=50, b=40),
            yaxis={'categoryorder':'total ascending'}
        )
        area_json = plotly_figure_json(fig_area)
        area_table_list = table_clean.head(15).to_dict(orient="records")

    # Cause & Time Chart
    cause_json = "{}"
    if "cause" in filtered.columns:
        cause_counts = filtered["cause"].value_counts().head(12).reset_index()
        cause_counts.columns = ["cause", "count"]
        fig_cause = px.bar(
            cause_counts,
            x="count",
            y="cause",
            orientation="h",
            text_auto=True,
            color_discrete_sequence=["#0f766e", "#14b8a6", "#34d399", "#a7f3d0"],
            title='Top Accident Causes'
        )
        fig_cause.update_traces(textfont_size=11, textposition='auto')
        fig_cause.update_layout(template='plotly_white', margin=dict(l=120, r=20, t=50, b=40))
        cause_json = plotly_figure_json(fig_cause)

    time_json = "{}"
    if "time_period" in filtered.columns:
        period = filtered["time_period"].value_counts().reindex(["Morning", "Afternoon", "Evening", "Night"]).fillna(0).reset_index()
        period.columns = ["period", "count"]
        fig_time = px.bar(
            period,
            x="period",
            y="count",
            text_auto=True,
            color_discrete_sequence=["#0f766e", "#14b8a6", "#34d399", "#a7f3d0"],
            title='Accident Count by Time Period'
        )
        fig_time.update_layout(template='plotly_white', xaxis_title='Time Period', yaxis_title='Accident Count', margin=dict(l=30, r=20, t=50, b=40))
        time_json = plotly_figure_json(fig_time)

    # Environment Charts
    weather_json = "{}"
    if "weather" in filtered.columns:
        w = filtered["weather"].value_counts().head(8).reset_index()
        w.columns = ["weather", "count"]
        fig_w = px.bar(
            w,
            x="weather",
            y="count",
            text_auto=True,
            color_discrete_sequence=["#0f766e", "#14b8a6", "#34d399", "#a7f3d0"],
            title='Accidents by Weather'
        )
        fig_w.update_layout(template='plotly_white', xaxis_title='Weather', yaxis_title='Accident Count', margin=dict(l=30, r=20, t=45, b=40))
        weather_json = plotly_figure_json(fig_w)

    density_json = "{}"
    if "traffic_density" in filtered.columns:
        t = filtered["traffic_density"].value_counts().reset_index()
        t.columns = ["traffic_density", "count"]
        fig_t = px.bar(
            t,
            x="traffic_density",
            y="count",
            text_auto=True,
            color_discrete_sequence=["#0f766e", "#14b8a6", "#34d399", "#a7f3d0"],
            title='Accidents by Traffic Density'
        )
        fig_t.update_layout(template='plotly_white', xaxis_title='Traffic Density', yaxis_title='Accident Count', margin=dict(l=30, r=20, t=45, b=40))
        density_json = plotly_figure_json(fig_t)

    # Provide a small sample of the filtered dataset so the UI can display
    # tabular data when chart rendering is not possible or when a fallback is needed.
    sample_records = []
    try:
        sample_df = filtered.head(50).replace({np.nan: None})
        sample_records = sample_df.to_dict(orient="records")
    except Exception:
        sample_records = []

    # Compute most dangerous places (by avg risk score, then by total accidents)
    danger_places = []
    try:
        danger_df = area_risk_table(filtered, "city")
        if not danger_df.empty:
            # treat NaN avg_risk_score as 0 for sorting
            danger_df["avg_risk_score"] = danger_df["avg_risk_score"].fillna(0)
            danger_df = danger_df.sort_values(["avg_risk_score", "total_accidents"], ascending=[False, False])
            danger_places = danger_df.head(10).replace({np.nan: None}).to_dict(orient="records")
    except Exception:
        danger_places = []

    return jsonify({
        "empty": False,
        "kpis": kpis,
        "charts": {
            "severity_chart": sev_json,
            "area_chart": area_json,
            "cause_chart": cause_json,
            "time_chart": time_json,
            "weather_chart": weather_json,
            "density_chart": density_json
        },
        "area_table": area_table_list,
        "sample": sample_records,
        "danger_places": danger_places
    })

@app.route("/api/government/hotspots")
def gov_hotspots():
    filtered = filter_dataset(request.args)
    valid = filtered.dropna(subset=["latitude", "longitude"]) if {"latitude", "longitude"}.issubset(filtered.columns) else pd.DataFrame()
    
    if valid.empty:
        return jsonify([])

    n = len(valid)
    hotspots = detect_hotspots(valid) if n >= MIN_POINTS_FOR_DBSCAN else city_level_fallback(valid)
    
    if not hotspots.empty:
        hotspots_clean = hotspots.replace({np.nan: None})
        return jsonify(hotspots_clean.head(10).to_dict(orient="records"))
    
    return jsonify([])

@app.route("/api/government/map/locations")
def gov_map_locations():
    filtered = filter_dataset(request.args)
    valid = filtered.dropna(subset=["latitude", "longitude"]) if {"latitude", "longitude"}.issubset(filtered.columns) else pd.DataFrame()
    m = accident_location_map(valid, max_points=900)
    return m._repr_html_()

@app.route("/api/government/map/heatmap")
def gov_map_heatmap():
    filtered = filter_dataset(request.args)
    valid = filtered.dropna(subset=["latitude", "longitude"]) if {"latitude", "longitude"}.issubset(filtered.columns) else pd.DataFrame()
    m = heatmap(valid)
    return m._repr_html_()

@app.route("/api/government/ml-meta")
def gov_ml_meta():
    cat_features = meta.get("categorical_features", [])
    num_features = meta.get("numeric_features", [])
    
    options = {}
    for f in cat_features:
        if f in df.columns:
            options[f] = sorted(df[f].dropna().astype(str).unique().tolist())
        else:
            options[f] = []
            
    medians = {}
    for f in num_features:
        if f in df.columns:
            medians[f] = float(df[f].median())
        else:
            medians[f] = 0.0
            
    return jsonify({
        "categorical_features": cat_features,
        "numeric_features": num_features,
        "options": options,
        "medians": medians
    })

@app.route("/api/government/predict", methods=["POST"])
def gov_predict():
    if model is None:
        return jsonify({"prediction": "Model not loaded"}), 500
        
    data = request.json
    inp = {}
    cat_features = meta.get("categorical_features", [])
    num_features = meta.get("numeric_features", [])
    
    for f in cat_features:
        inp[f] = str(data.get(f, "Unknown"))
    for f in num_features:
        inp[f] = float(data.get(f, 0.0))
        
    try:
        pred_df = pd.DataFrame([inp])
        pred = model.predict(pred_df)[0]
        return jsonify({"prediction": str(pred)})
    except Exception as e:
        return jsonify({"prediction": f"Error: {e}"}), 500

@app.route("/api/government/recommendations")
def gov_recs():
    mode = request.args.get("mode", "city")
    value = request.args.get("value", "")
    col = "city" if mode == "city" else "cause"
    
    recs, subset, title = recommendations_for_selection(df, col, value, 8)
    return jsonify({
        "title": title,
        "count": len(subset),
        "recs": recs
    })


@app.route("/api/chatbot", methods=["POST"])
def chatbot():
    data = request.get_json(silent=True) or {}
    return jsonify({"reply": chatbot_reply(data.get("message", ""), data.get("filters", {}))})

# ============================================================
# REST APIs - PUBLIC TRAVELLER
# ============================================================

@app.route("/api/public/cities")
def public_cities():
    cities = sorted(df["city"].dropna().astype(str).unique().tolist()) if "city" in df.columns else []
    return jsonify(cities)

@app.route("/api/public/city-summary")
def public_city_summary():
    city = request.args.get("city", "")
    city_df = df[df["city"].astype(str).str.lower() == city.lower()].copy()
    
    total_accidents = len(city_df)
    
    fatal_records = 0
    if "accident_severity" in city_df.columns:
        fatal_records = int((city_df["accident_severity"].astype(str).str.lower() == "fatal").sum())
        
    dominant_cause = "N/A"
    if "cause" in city_df.columns:
        cause_counts = city_df["cause"].dropna().astype(str).value_counts()
        dominant_cause = cause_counts.index[0] if not cause_counts.empty else "N/A"
        
    valid_city_df = city_df.dropna(subset=["latitude", "longitude"])
    if not valid_city_df.empty:
        center = [float(valid_city_df["latitude"].mean()), float(valid_city_df["longitude"].mean())]
    else:
        center = INDIA_CENTER
        
    return jsonify({
        "total_accidents": total_accidents,
        "fatal_records": fatal_records,
        "dominant_cause": dominant_cause,
        "center": center
    })

@app.route("/api/public/map/cluster")
def public_map_cluster():
    city = request.args.get("city", "")
    city_df = df[df["city"].astype(str).str.lower() == city.lower()].copy()
    valid_city_df = city_df.dropna(subset=["latitude", "longitude"])
    center = (valid_city_df["latitude"].mean(), valid_city_df["longitude"].mean()) if not valid_city_df.empty else INDIA_CENTER
    m = accident_count_cluster_map(valid_city_df, center=center, zoom_start=11, max_points=5000)
    return m._repr_html_()

@app.route("/api/public/city-accidents")
def public_city_accidents():
    city = request.args.get("city", "")
    city_df = df[df["city"].astype(str).str.lower() == city.lower()].copy()
    valid_city_df = city_df.dropna(subset=["latitude", "longitude"])
    
    center = [float(valid_city_df["latitude"].mean()), float(valid_city_df["longitude"].mean())] if not valid_city_df.empty else INDIA_CENTER
    
    if len(valid_city_df) > 1500:
        sampled = valid_city_df.sample(1500, random_state=42)
    else:
        sampled = valid_city_df
        
    accidents = sampled[["latitude", "longitude"]].to_dict(orient="records")
    return jsonify({
        "center": center,
        "accidents": accidents
    })

@app.route("/api/public/find-route", methods=["POST"])
def public_find_route():
    data = request.json
    city = data.get("city")
    start_lat = float(data.get("start_lat"))
    start_lon = float(data.get("start_lon"))
    dest_lat = float(data.get("dest_lat"))
    dest_lon = float(data.get("dest_lon"))
    
    city_df = df[df["city"].astype(str).str.lower() == city.lower()].copy()
    
    routes = get_route_alternatives(start_lat, start_lon, dest_lat, dest_lon)
    if not routes:
        return jsonify({
            "success": False,
            "error": "Unable to reach a routing service. Check your internet connection and try again shortly."
        })
        
    best = select_safest_route(routes, city_df)
    if best is None:
        return jsonify({"success": False, "error": "Could not select safest route"})
        
    return jsonify({
        "success": True,
        "distance_km": best["distance_km"],
        "duration_min": best["duration_min"],
        "exposure": best["exposure"]
    })

@app.route("/api/public/map/route")
def public_map_route():
    city = request.args.get("city")
    start_lat = float(request.args.get("start_lat"))
    start_lon = float(request.args.get("start_lon"))
    dest_lat = float(request.args.get("dest_lat"))
    dest_lon = float(request.args.get("dest_lon"))
    
    city_df = df[df["city"].astype(str).str.lower() == city.lower()].copy()
    
    routes = get_route_alternatives(start_lat, start_lon, dest_lat, dest_lon)
    best = select_safest_route(routes, city_df) if routes else None
    
    route_geom = best["route"].get("geometry", {}).get("coordinates", []) if best else None
    center = ((start_lat + dest_lat) / 2, (start_lon + dest_lon) / 2)
    
    m = route_map(
        center=center,
        start=(start_lat, start_lon),
        destination=(dest_lat, dest_lon),
        route_geometry=route_geom,
        accident_points=city_df
    )
    return m._repr_html_()

@app.route("/api/public/nearest-accident")
def public_nearest_accident():
    lat = float(request.args.get("lat"))
    lon = float(request.args.get("lon"))
    
    nearest, distance_km = nearest_accident_location(lat, lon, df)
    if nearest is None or distance_km is None:
        return jsonify({
            "nearest_accident": None,
            "distance_km": 0,
            "zone": 0,
            "display_message": "No historical accident coordinate is available for proximity monitoring.",
            "voice_message": None
        })
        
    if distance_km <= 1.0:
        zone = 1
        display_message = f"🚨 VERY NEAR ACCIDENT AREA — You are within approximately {distance_km:.2f} km of a historically recorded accident location. Slow down and drive carefully."
        voice_message = "Warning. You are within one kilometer of a historically recorded accident area. Please slow down and drive safely."
    elif distance_km <= 2.0:
        zone = 2
        display_message = f"⚠️ ACCIDENT AREA NEARBY — You are within approximately {distance_km:.2f} km of a historically recorded accident location. Stay alert and drive safely."
        voice_message = "Attention. You are within two kilometers of a historically recorded accident area. Please stay alert and drive safely."
    elif distance_km <= 5.0:
        zone = 5
        display_message = f"🟡 ACCIDENT-PRONE AREA AHEAD — You are within approximately {distance_km:.2f} km of a historically recorded accident location. Please remain alert."
        voice_message = "Attention. You are within five kilometers of a historically recorded accident area. Please stay alert and drive safely."
    else:
        zone = 0
        display_message = f"🟢 No immediate historical accident warning. You are currently {distance_km:.2f} km away from the nearest recorded accident location."
        voice_message = None

    nearest_dict = {
        "city": str(nearest.get("city", "Unknown")),
        "cause": str(nearest.get("cause", "Unknown"))
    }
    
    return jsonify({
        "nearest_accident": nearest_dict,
        "distance_km": float(distance_km),
        "zone": zone,
        "display_message": display_message,
        "voice_message": voice_message
    })

# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
