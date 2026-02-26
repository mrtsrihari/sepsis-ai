# Sepsis-AI Prototype

Hour-level binary sepsis risk prediction prototype (tabular ML).

Project layout (prototype):

sepsis-ai/
  - data/ (raw, processed)
  - src/ (data_loader, preprocessing, feature_engineering, train, evaluate, predict)
  - models/ (saved models and pipelines)
  - app/ (FastAPI app)
  - requirements.txt
  - Dockerfile

This scaffold uses patient-level splits, SMOTE for imbalance, XGBoost as main model, and SHAP for explainability.

## Serving: /predict

The FastAPI server exposes a `/predict` endpoint that accepts a JSON body with a `features` object mapping feature names to values. The server will order features using the saved `models/feature_names.joblib` when present and fill any missing features with `null`/`NaN` before applying the saved preprocessor.

Minimal example payload (works as a quick smoke test):

```
POST /predict
Content-Type: application/json

{
  "features": {
    "HR": 80,
    "O2Sat": 95,
    "Temp": 36.8
  }
}
```

Notes:
- The server fills missing features with `NaN` and will attempt to apply the stored preprocessor. If the preprocessor rejects the input shape, the server returns HTTP 400 with a message describing the mismatch.
- For reliable predictions, provide the full feature set matching `models/feature_names.joblib` (the pipeline was trained on ~43 features). See `models/feature_names.joblib` to inspect the required names.

Example Python request (quick test):

```python
import requests

payload = {
    "features": {"HR": 80, "O2Sat": 95, "Temp": 36.8}
}
resp = requests.post('http://127.0.0.1:8000/predict', json=payload, timeout=10)
print(resp.status_code, resp.json())
```

## How to run

Quick steps to set up and run the prototype locally (Windows and POSIX compatible):

1. Create and activate a Python virtual environment (Windows PowerShell shown):

```powershell
python -m venv .venv
& .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. (Optional) Prepare data and train the model end-to-end:

```powershell
# from project root
python run_pipeline.py
```

3. Start the FastAPI server (recommended to run from the `app` folder on Windows to avoid reload import issues):

```powershell
Push-Location app
.\..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
Pop-Location
```

Or, from project root (POSIX/macOS):

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

4. Quick test the server (Python):

```python
import requests
payload = {"features": {"HR": 80, "O2Sat": 95, "Temp": 36.8}}
resp = requests.post('http://127.0.0.1:8000/predict', json=payload, timeout=10)
print(resp.status_code, resp.json())
```

Notes and troubleshooting
- The server will attempt to order features using `models/feature_names.joblib` and fills missing features with `null`/`NaN`. For deterministic results, POST the full feature vector matching `models/feature_names.joblib`.
- On PowerShell, use `curl.exe` (not the `curl` alias) or `Invoke-RestMethod` with headers as a dictionary to avoid header-binding errors.
- If you make code edits and the server doesn't reflect them, stop any existing uvicorn processes bound to port 8000 and restart the server (see above).


