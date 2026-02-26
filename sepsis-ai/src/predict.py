# predict.py

import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from pathlib import Path

# Resolve model paths relative to project root
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sepsis_model.pkl"
PREPROC_PATH = ROOT / "models" / "preprocessor.joblib"
FEATURE_NAMES_PATH = ROOT / "models" / "feature_names.joblib"

# Load once when module is imported
model = joblib.load(str(MODEL_PATH))

try:
    pre = joblib.load(str(PREPROC_PATH))
except Exception:
    pre = None

try:
    feature_names: List[str] = joblib.load(str(FEATURE_NAMES_PATH))
except Exception:
    feature_names = []

# Risk thresholds
LOW_THRESHOLD = 0.01
HIGH_THRESHOLD = 0.1


def predict_sepsis(features: Dict[str, Any]) -> Dict[str, Any]:
    incoming = features or {}

    # Align features to training order
    if feature_names:
        row = {name: incoming.get(name, np.nan) for name in feature_names}
        X_df = pd.DataFrame([row], columns=feature_names)
    else:
        X_df = pd.DataFrame([incoming])

    # Apply preprocessing
    if pre is not None:
        X_proc = pre.transform(X_df)
    else:
        X_proc = X_df.values

    # Get probability
    prob = float(model.predict_proba(X_proc)[0, 1])

    # Binary prediction
    pred = int(prob >= 0.2)

    # Risk stratification
    if prob < LOW_THRESHOLD:
        risk_label = "Low Risk"
    elif prob < HIGH_THRESHOLD:
        risk_label = "Moderate Risk"
    else:
        risk_label = "High Risk"

    return {
        "sepsis_probability": prob,
        "sepsis_prediction": pred,
        "risk_label": risk_label
    }