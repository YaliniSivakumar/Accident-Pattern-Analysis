import numpy as np
import pandas as pd
from utils.preprocessing import risk_label

def dominant_value(df,column):
    if df.empty or column not in df.columns: return None
    s=df[column].dropna(); return s.value_counts().idxmax() if not s.empty else None

def area_risk_table(df,group_col="city"):
    if df.empty or group_col not in df.columns: return pd.DataFrame()
    out=df.groupby(group_col,observed=True).size().reset_index(name="total_accidents")
    if "accident_severity" in df.columns:
        g=df.groupby(group_col,observed=True)["accident_severity"]
        out["fatal_accidents"]=g.apply(lambda s:(s=="fatal").sum()).values
        out["major_accidents"]=g.apply(lambda s:(s=="major").sum()).values
    else: out["fatal_accidents"]=0; out["major_accidents"]=0
    if "risk_score" in df.columns:
        out["avg_risk_score"]=df.groupby(group_col,observed=True)["risk_score"].mean().values
        out["risk_level"]=out["avg_risk_score"].apply(risk_label)
    else: out["avg_risk_score"]=np.nan; out["risk_level"]="UNKNOWN"
    return out.sort_values("total_accidents",ascending=False).reset_index(drop=True)

def summary_kpis(df):
    if df.empty:return {}
    k={"total_accidents":len(df)}
    if "accident_severity" in df.columns:
        k["fatal_accidents"]=int((df["accident_severity"]=="fatal").sum()); k["major_accidents"]=int((df["accident_severity"]=="major").sum()); k["minor_accidents"]=int((df["accident_severity"]=="minor").sum())
    if "city" in df.columns:k["num_cities"]=df["city"].nunique()
    if "state" in df.columns:k["num_states"]=df["state"].nunique()
    if "risk_score" in df.columns:k["avg_risk_score"]=round(df["risk_score"].mean(),3)
    if "casualties" in df.columns:k["total_casualties"]=int(df["casualties"].sum())
    return k
