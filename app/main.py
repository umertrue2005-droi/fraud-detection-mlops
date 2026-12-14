"""FastAPI service for real-time fraud prediction."""
import json
import os
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
META_PATH = MODEL_PATH.with_name("metadata.json")
THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
POD_NAME = os.getenv("HOSTNAME", socket.gethostname())

FEATURES = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]

# ---------- Prometheus metrics ----------
REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "Request latency", ["path"])
PREDICTIONS = Counter("fraud_predictions_total", "Predictions made", ["result"])
FRAUD_PROBA = Histogram(
    "fraud_probability", "Predicted fraud probability",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
MODEL_LOADED = Gauge("model_loaded", "1 if the model is loaded")

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run: python -m src.train")
    state["model"] = joblib.load(MODEL_PATH)
    state["meta"] = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    MODEL_LOADED.set(1)
    yield
    MODEL_LOADED.set(0)


app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="Random Forest model that classifies transactions as Fraudulent or Legitimate.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if path != "/metrics":
        LATENCY.labels(path).observe(time.perf_counter() - start)
        REQUESTS.labels(request.method, path, response.status_code).inc()
    return response


# ---------- Schemas ----------
class Transaction(BaseModel):
    distance_from_home: float = Field(..., ge=0, description="km from cardholder's home")
    distance_from_last_transaction: float = Field(..., ge=0, description="km from last transaction")
    ratio_to_median_purchase_price: float = Field(..., ge=0, description="amount / median purchase")
    repeat_retailer: int = Field(..., ge=0, le=1)
    used_chip: int = Field(..., ge=0, le=1)
    used_pin_number: int = Field(..., ge=0, le=1)
    online_order: int = Field(..., ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "distance_from_home": 120.5,
                "distance_from_last_transaction": 35.2,
                "ratio_to_median_purchase_price": 6.8,
                "repeat_retailer": 0,
                "used_chip": 0,
                "used_pin_number": 0,
                "online_order": 1,
            }
        }
    }


class Prediction(BaseModel):
    prediction: str
    is_fraud: bool
    fraud_probability: float
    threshold: float
    model_run_id: str | None
    served_by: str


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


def _predict(rows: list[Transaction]) -> list[Prediction]:
    model = state.get("model")
    if model is None:
        raise HTTPException(503, "Model not loaded")
    X = pd.DataFrame([r.model_dump() for r in rows])[FEATURES]
    probas = model.predict_proba(X)[:, 1]
    out = []
    for p in probas:
        is_fraud = bool(p >= THRESHOLD)
        label = "Fraudulent" if is_fraud else "Legitimate"
        PREDICTIONS.labels(label).inc()
        FRAUD_PROBA.observe(float(p))
        out.append(Prediction(
            prediction=label,
            is_fraud=is_fraud,
            fraud_probability=round(float(p), 4),
            threshold=THRESHOLD,
            model_run_id=state["meta"].get("mlflow_run_id"),
            served_by=POD_NAME,
        ))
    return out


# ---------- Routes ----------
@app.get("/")
def root():
    return {"service": "fraud-detection-api", "docs": "/docs", "pod": POD_NAME}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state, "pod": POD_NAME}


@app.get("/model-info")
def model_info():
    return state.get("meta", {})


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    return _predict([tx])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    return _predict(req.transactions)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
