import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from utils.gis_utils import valid_coords
MIN_POINTS_FOR_DBSCAN=30; EARTH_RADIUS_KM=6371.

def detect_hotspots(df,eps_km=2.0,min_samples=8):
    pts=valid_coords(df)
    if len(pts)<MIN_POINTS_FOR_DBSCAN:return pd.DataFrame()
    db=DBSCAN(eps=eps_km/EARTH_RADIUS_KM,min_samples=min_samples,metric="haversine").fit(np.radians(pts[["latitude","longitude"]].values)); pts=pts.copy(); pts["cluster_id"]=db.labels_; clustered=pts[pts.cluster_id!=-1]
    if clustered.empty:return pd.DataFrame()
    rows=[]
    for cid,g in clustered.groupby("cluster_id"):
        rows.append({"cluster_id":int(cid),"center_lat":g.latitude.mean(),"center_lon":g.longitude.mean(),"accident_count":len(g),"fatal_count":int((g.accident_severity=="fatal").sum()) if "accident_severity" in g else 0,"dominant_city":g.city.mode().iloc[0] if "city" in g and not g.city.mode().empty else "N/A","dominant_cause":g.cause.mode().iloc[0] if "cause" in g and not g.cause.mode().empty else "N/A"})
    return pd.DataFrame(rows).sort_values("accident_count",ascending=False).reset_index(drop=True)

def city_level_fallback(df):
    pts=valid_coords(df)
    if pts.empty or "city" not in pts:return pd.DataFrame()
    rows=[]
    for city,g in pts.groupby("city"):rows.append({"cluster_id":city,"center_lat":g.latitude.mean(),"center_lon":g.longitude.mean(),"accident_count":len(g),"fatal_count":int((g.accident_severity=="fatal").sum()) if "accident_severity" in g else 0})
    return pd.DataFrame(rows).sort_values("accident_count",ascending=False).reset_index(drop=True)
