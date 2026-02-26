& .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

 uvicorn main:app --host 127.0.0.1 --port 8001

 Start-Process -NoNewWindow -FilePath .\.venv\Scripts\python.exe -ArgumentList '-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000'


Python: implementation language.
venv
FastAPI: web framework for the HTTP API (/predict, /explain, /features, /health, / HTML).
Uvicorn: ASGI server to run the FastAPI app.
XGBoost: primary ML model (XGBClassifier).
scikit-learn: preprocessing, pipeline utilities, metrics, cross‑validation.
imbalanced-learn (SMOTE): oversampling for class imbalance during training.
pandas / numpy: data loading, feature engineering, numeric arrays.
joblib: saving/loading model and preprocessor artifacts.
SHAP: explainability (optional /explain endpoint).

cd sepsis-ai
.\.venv\Scripts\Activate.ps1

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Start-Process -NoNewWindow -FilePath .\.venv\Scripts\python.exe -ArgumentList '-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000'