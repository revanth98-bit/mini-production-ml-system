"""Mini ML inference API; demonstration only, not for medical decisions."""
import json
from pathlib import Path
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from serving.schemas import PredictionRequest, PredictionResponse

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(
    title="Diagnostic Classification ML Demonstration",
    version="1.0.0",
    description="Research demonstration only; not for clinical decisions",
)

@lru_cache(maxsize=1)
def load_artifacts():
    try:
        model = joblib.load(ROOT / "artifacts/model.joblib")
        meta = json.loads((ROOT / "artifacts/metadata.json").read_text())
        return model, meta
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Model artifacts unavailable") from exc

@app.get("/health")
def health():
    try:
        load_artifacts()
        return {"status": "ok", "model_loaded": True}
    except HTTPException:
        raise HTTPException(status_code=503, detail="Model unavailable")

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    model, meta = load_artifacts()
    expected = set(meta["features"])
    if set(payload.features) != expected:
        raise HTTPException(status_code=422, detail={
            "missing": sorted(expected - set(payload.features)),
            "unexpected": sorted(set(payload.features) - expected),
        })
    row = pd.DataFrame([payload.features], columns=meta["features"])
    try:
        probability = float(model.predict_proba(row)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Scoring temporarily unavailable") from exc
    return PredictionResponse(
        predicted_label="malignant" if probability >= meta["threshold"] else "benign",
        malignant_probability=probability,
        threshold=meta["threshold"],
        model_version="1.0.0",
    )
