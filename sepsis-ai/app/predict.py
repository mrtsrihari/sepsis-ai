import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sepsis_model.pkl"
PREPROC_PATH = ROOT / "models" / "preprocessor.joblib"
FEATURE_NAMES_PATH = ROOT / "models" / "feature_names.joblib"

model = joblib.load(str(MODEL_PATH))

try:
    pre = joblib.load(str(PREPROC_PATH))
except Exception:
    pre = None

try:
    feature_names: List[str] = joblib.load(str(FEATURE_NAMES_PATH))
except Exception:
    feature_names = []

LOW_THRESHOLD = 0.05 
HIGH_THRESHOLD = 0.1


def predict_sepsis(features: Dict[str, Any]):

    row = {name: features.get(name, np.nan) for name in feature_names}
    X_df = pd.DataFrame([row], columns=feature_names)

    if pre:
        X_proc = pre.transform(X_df)
    else:
        X_proc = X_df.values

    prob = float(model.predict_proba(X_proc)[0, 1])
    pred = int(prob >= 0.2)

    if prob < LOW_THRESHOLD:
        risk = "Low Risk"
    elif prob < HIGH_THRESHOLD:
        risk = "Moderate Risk"
    else:
        risk = "High Risk"

    return {
        "sepsis_probability": prob,
        "sepsis_prediction": pred,
        "risk_label": risk
    }