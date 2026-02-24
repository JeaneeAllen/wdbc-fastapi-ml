import os
import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

MODEL_PATH = "/var/data/wdbc_uci_pipeline.joblib"

# Simple “verification” for class assignment
EXPECTED_TOKEN = os.getenv("API_TOKEN", "mysecrettoken123")

app = FastAPI(title="WDBC Binary Classifier API", version="1.0")

pipeline = None

# These must match your training feature columns EXACTLY
FEATURE_COLUMNS = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
    "compactness_worst", "concavity_worst", "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]

class PredictRequest(BaseModel):
    features: dict  # {"radius_mean": 14.0, ...}

@app.on_event("startup")
def load_model():
    global pipeline
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run train_and_save_pipeline.py first.")
    pipeline = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": pipeline is not None}

@app.post("/predict")
def predict(payload: PredictRequest, x_api_key: str = Header(default=None)):
    # 1) Verify user
    if x_api_key != EXPECTED_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized: invalid API token")

    # 2) Validate feature keys
    missing = [c for c in FEATURE_COLUMNS if c not in payload.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing[:5]}...")

    # 3) Build a single-row DataFrame in the correct order
    row = {c: payload.features[c] for c in FEATURE_COLUMNS}
    data = pd.DataFrame([row])

    # 4) Predict
    predictions = pipeline.predict(data)
    pred = int(predictions[0])

    label = "malignant" if pred == 1 else "benign"
    return {"prediction": pred, "label": label}

# To run this API, in terminal use: uvicorn api_app:app --reload
# To test the API in browser, use: http://127.0.1:8000/docs
# use header: x-api-key: mysecrettoken123