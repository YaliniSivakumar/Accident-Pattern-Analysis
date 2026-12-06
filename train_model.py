from pathlib import Path
import json, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from utils.preprocessing import get_clean_dataset,ML_CATEGORICAL_FEATURES,ML_NUMERIC_FEATURES,ML_TARGET
BASE_DIR=Path(__file__).resolve().parent; DATA_PATH=BASE_DIR/"data"/"accident_data.csv"; MODEL_DIR=BASE_DIR/"model"; MODEL_DIR.mkdir(exist_ok=True)
df=get_clean_dataset(DATA_PATH)
cat=[c for c in ML_CATEGORICAL_FEATURES if c in df.columns]; num=[c for c in ML_NUMERIC_FEATURES if c in df.columns]
df=df.dropna(subset=[ML_TARGET]); X=df[cat+num].copy(); y=df[ML_TARGET].astype(str)
for c in cat:X[c]=X[c].astype(str).fillna("Unknown")
for c in num:X[c]=pd.to_numeric(X[c],errors="coerce").fillna(X[c].median())
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cat),("num","passthrough",num)])
model=RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=-1)
pipe=Pipeline([("preprocessor",pre),("classifier",model)]);pipe.fit(Xtr,ytr);pred=pipe.predict(Xte)
metrics={"accuracy":round(accuracy_score(yte,pred),4),"precision_macro":round(precision_score(yte,pred,average="macro",zero_division=0),4),"recall_macro":round(recall_score(yte,pred,average="macro",zero_division=0),4),"f1_macro":round(f1_score(yte,pred,average="macro",zero_division=0),4)}
joblib.dump(pipe,MODEL_DIR/"accident_model.pkl")
meta={"categorical_features":cat,"numeric_features":num,"target":ML_TARGET,"class_labels":sorted(y.unique().tolist()),"metrics":metrics}
joblib.dump(meta,MODEL_DIR/"model_metadata.pkl");(MODEL_DIR/"model_metadata.json").write_text(json.dumps(meta,indent=2));print(metrics)
