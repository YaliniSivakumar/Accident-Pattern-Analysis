from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

IDEAL_FIELDS = ["accident_id","city","state","district","latitude","longitude","date","time","hour","day_of_week","is_weekend","road_type","road_condition","lanes","traffic_signal","weather","visibility","temperature","traffic_density","cause","accident_severity","vehicle_type","driver_age","vehicles_involved","casualties","is_peak_hour","festival","risk_score"]
SEVERITY_ORDER = ["minor", "major", "fatal"]
SEVERITY_COLORS = {"minor":"#22c55e", "major":"#f59e0b", "fatal":"#ef4444"}
RISK_BINS = [0.0,0.25,0.50,0.75,1.01]
RISK_LABELS = ["LOW","MODERATE","HIGH","VERY HIGH"]
ML_CATEGORICAL_FEATURES = ["city","state","road_type","weather","visibility","traffic_density","cause","day_of_week","festival"]
ML_NUMERIC_FEATURES = ["hour","lanes","traffic_signal","temperature","vehicles_involved","is_weekend","is_peak_hour"]
ML_TARGET = "accident_severity"

def is_available(df, column):
    return column in df.columns and df[column].notna().any()

def load_data(path):
    path = Path(path)
    if not path.exists(): return pd.DataFrame()
    try: return pd.read_csv(path)
    except Exception: return pd.DataFrame()

def clean_data(df):
    if df.empty: return df
    df = df.copy().drop_duplicates()
    for col in ["latitude","longitude","hour","lanes","traffic_signal","temperature","vehicles_involved","casualties","risk_score"]:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")
    if "date" in df.columns: df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "latitude" in df.columns: df.loc[~df["latitude"].between(-90,90),"latitude"] = np.nan
    if "longitude" in df.columns: df.loc[~df["longitude"].between(-180,180),"longitude"] = np.nan
    for col in ["city","state","cause","weather","visibility","traffic_density","road_type","accident_severity","day_of_week","festival"]:
        if col in df.columns: df[col] = df[col].astype("string").str.strip()
    if "accident_severity" in df.columns: df["accident_severity"] = df["accident_severity"].str.lower()
    return df

def engineer_features(df):
    if df.empty: return df
    df=df.copy()
    if "date" in df.columns:
        df["month"]=df["date"].dt.month; df["year"]=df["date"].dt.year
    if "hour" in df.columns:
        def period(h):
            if pd.isna(h): return np.nan
            h=int(h)
            if 5<=h<12: return "Morning"
            if 12<=h<17: return "Afternoon"
            if 17<=h<21: return "Evening"
            return "Night"
        df["time_period"]=df["hour"].apply(period)
    if "is_weekend" not in df.columns and "day_of_week" in df.columns:
        df["is_weekend"]=df["day_of_week"].astype(str).str.lower().isin({"saturday","sunday"}).astype(int)
    if "is_peak_hour" not in df.columns and "hour" in df.columns:
        df["is_peak_hour"]=df["hour"].isin([7,8,9,17,18,19]).astype(int)
    return df

def get_clean_dataset(path): return engineer_features(clean_data(load_data(path)))

def risk_label(score):
    if pd.isna(score): return "UNKNOWN"
    idx=np.digitize([float(score)],RISK_BINS)[0]-1
    return RISK_LABELS[max(0,min(idx,len(RISK_LABELS)-1))]
