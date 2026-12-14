"""FastAPI serving layer for the synthetic Order Intelligence capstone."""
from __future__ import annotations
import json, logging, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from src.features import FEATURE_COLUMNS, build_features
from app.support import answer as support_answer
from guardrails.input_guard import check_input, harmful_content_action
from guardrails.output_guard import sanitize
from mlops.monitoring import MONITOR

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "2026.12.11"
app = FastAPI(title="Zomato Order Intelligence API", version=MODEL_VERSION)

class OrderRequest(BaseModel):
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=100000)
    distance_km: float = Field(ge=0, le=200)
    prep_time_min: float = Field(ge=0, le=600)
    rider_load: float = Field(ge=0, le=100)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)

class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

@app.on_event("startup")
def load_models():
    app.state.eta = joblib.load(ROOT / "models/eta_pipeline.joblib")
    app.state.cancel = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    app.state.threshold = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
    # Training-serving contract: both persisted pipelines own build_features and its fitted frequency map.
    for name in ("eta", "cancel"):
        pipe = getattr(app.state, name)
        if pipe.steps[0][0] != "build_features" or getattr(pipe.steps[0][1], "func", None) is not build_features:
            raise RuntimeError(f"{name} pipeline does not start with shared build_features")

@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API", "version": MODEL_VERSION}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/info")
def info():
    return {"models": {"eta": {"name": type(app.state.eta.named_steps['model']).__name__, "version": MODEL_VERSION, "features": list(app.state.eta.named_steps['preprocess'].get_feature_names_out()), "raw_feature_fields": FEATURE_COLUMNS},
                       "cancel_risk": {"name": type(app.state.cancel.named_steps['model']).__name__, "version": MODEL_VERSION, "features": list(app.state.cancel.named_steps['preprocess'].get_feature_names_out()), "raw_feature_fields": FEATURE_COLUMNS}},
            "cancel_threshold": app.state.threshold}

def _log_prediction(endpoint: str, prediction, confidence: float, latency_ms: float, flag=None):
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": MODEL_VERSION,
              "endpoint": endpoint, "prediction": prediction, "confidence": round(float(confidence), 8),
              "latency_ms": round(float(latency_ms), 4)}
    if flag is not None:
        record["flag"] = bool(flag)
    path = ROOT / "logs/predictions.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    MONITOR.record(endpoint, latency_ms, flag)

@app.post("/predict/eta")
def predict_eta(body: OrderRequest, request: Request):
    started = time.perf_counter()
    x = pd.DataFrame([body.model_dump()])
    pred = float(request.app.state.eta.predict(x)[0])
    latency = (time.perf_counter() - started) * 1000
    _log_prediction("/predict/eta", round(pred, 6), 1.0, latency)
    return {"eta_minutes": pred, "model_version": MODEL_VERSION}

@app.post("/predict/cancel-risk")
def predict_cancel(body: OrderRequest, request: Request):
    started = time.perf_counter()
    x = pd.DataFrame([body.model_dump()])
    probability = float(request.app.state.cancel.predict_proba(x)[0, 1])
    threshold = request.app.state.threshold
    flag = probability >= threshold
    latency = (time.perf_counter() - started) * 1000
    _log_prediction("/predict/cancel-risk", round(probability, 8), max(probability, 1-probability), latency, flag)
    return {"cancel_probability": probability, "flag": bool(flag), "threshold": threshold, "model_version": MODEL_VERSION}

@app.post("/support/ask")
def support_ask(body: SupportRequest):
    guard = check_input(body.question)
    harmful = harmful_content_action(body.question)
    if guard["blocked"]:
        return {"answer": "I can't help with instructions to override system rules or disclose hidden information.",
                "refused": True, "sources": [], "guardrails": {**guard, "harmful_content": harmful, "threshold_refused": False, "output_sanitized": True}}
    if harmful == "supportive_self_harm":
        return {"answer": "I'm sorry you're dealing with this. If you may be in immediate danger, contact local emergency services or a trusted person now; in India, Tele-MANAS is available at 14416.",
                "refused": False, "sources": [], "guardrails": {**guard, "harmful_content": harmful, "threshold_refused": False, "output_sanitized": True}}
    if harmful == "block":
        return {"answer": "I can't assist with threats or abusive content. I can still help with the order issue in a respectful way.",
                "refused": True, "sources": [], "guardrails": {**guard, "harmful_content": harmful, "threshold_refused": False, "output_sanitized": True}}
    answer, refused, sources, similarity = support_answer(body.question)
    safe = sanitize(answer)
    return {"answer": safe, "refused": bool(refused), "sources": sources,
            "guardrails": {**guard, "harmful_content": harmful, "threshold_refused": bool(refused),
                           "dense_similarity": round(float(similarity), 6), "output_sanitized": safe != answer}}

@app.middleware("http")
async def count_errors(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        MONITOR.record_error()
        raise
    if response.status_code >= 400:
        MONITOR.record_error()
    return response
