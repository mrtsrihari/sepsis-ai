# main.py

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Dict, Any
from predict import predict_sepsis, feature_names

app = FastAPI(title="Sepsis-AI Predict")


class PredictRequest(BaseModel):
    features: Dict[str, Any]


@app.get("/")
def index():
    if feature_names:
        fields_html = ""
        for name in feature_names:
            fields_html += f'<label><strong>{name}</strong>: <input name="{name}"/></label><br>'
    else:
        fields_html = "<p>Feature names not loaded. Use /features endpoint.</p>"

    html = f"""
    <!doctype html>
    <html>
        <head>
            <title>Sepsis-AI</title>
            <style>
                body {{ font-family: Arial; margin: 30px; }}
                input {{ width: 250px; margin: 4px 0; }}
                button {{ margin-top: 10px; }}
                pre {{ background:#f5f5f5; padding:10px; }}
            </style>
        </head>
        <body>
            <h1>Sepsis-AI Prediction</h1>
            <form id="form">
                {fields_html}
                <button type="submit">Predict</button>
            </form>
            <pre id="result"></pre>

            <script>
            const form = document.getElementById("form");
            const result = document.getElementById("result");

            form.addEventListener("submit", async (e) => {{
                e.preventDefault();
                const data = {{}};
                Array.from(form.elements).forEach(el => {{
                    if (!el.name) return;
                    if (el.value === "") return;
                    const val = Number(el.value);
                    data[el.name] = isNaN(val) ? el.value : val;
                }});

                const response = await fetch("/predict", {{
                    method: "POST",
                    headers: {{"Content-Type": "application/json"}},
                    body: JSON.stringify({{ features: data }})
                }});

                const json = await response.json();
                result.textContent = JSON.stringify(json, null, 2);
            }});
            </script>
        </body>
    </html>
    """
    return HTMLResponse(content=html)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/features")
def get_features():
    return {"count": len(feature_names), "features": feature_names}


@app.post("/predict")
def predict(sample: PredictRequest):
    try:
        return predict_sepsis(sample.features)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))