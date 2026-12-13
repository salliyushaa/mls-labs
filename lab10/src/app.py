import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp

MODEL_PATH = os.getenv("MODEL_PATH", "lab10/results/fashion_mnist_model.onnx")
LOG_PATH = os.getenv("LOG_PATH", "lab10/logs/requests.jsonl")
REF_PATH = os.getenv("REF_PATH", "lab10/results/reference_means.npy")

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

state = {
    "session": None,
    "reference_means": None,
    "recent_means": [],
}


def validate_and_preprocess(raw_image) -> np.ndarray:
    """Валидирует вход (28x28 или 1x28x28, float32, диапазон [-1.0, 1.0]) и возвращает (1, 1, 28, 28)."""
    try:
        arr = np.asarray(raw_image, dtype=np.float32)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Input image must be numeric float32 array: {exc}") from exc

    if arr.shape == (28, 28):
        arr = arr[None, None, :, :]
    elif arr.shape == (1, 28, 28):
        arr = arr[None, :, :, :]
    else:
        raise ValueError(f"Invalid input shape {arr.shape}. Expected (28, 28) or (1, 28, 28).")

    if not np.isfinite(arr).all():
        raise ValueError("Input contains NaN or Inf values.")

    min_val, max_val = float(arr.min()), float(arr.max())
    if min_val < -1.0001 or max_val > 1.0001:
        raise ValueError(
            f"Input values out of normalized range [-1.0, 1.0]: got [{min_val:.4f}, {max_val:.4f}]."
        )

    return np.ascontiguousarray(arr, dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Вычисляет Population Stability Index (PSI) между эталонным и текущим распределениями."""
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(reference, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    ref_pct = np.clip(ref_counts / max(len(reference), 1), 1e-6, 1.0)
    cur_pct = np.clip(cur_counts / max(len(current), 1), 1e-6, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_drift(reference: np.ndarray, recent: np.ndarray) -> dict:
    ks_stat, p_value = ks_2samp(reference, recent)
    psi_val = compute_psi(reference, recent)
    alert = bool((p_value < 0.01) or (psi_val > 0.2))
    return {
        "n_recent": int(len(recent)),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": round(float(p_value), 6),
        "psi": round(float(psi_val), 4),
        "drift_alert": alert,
        "alert_rule": "p < 0.01 or PSI > 0.2",
    }


def log_request(record: dict):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Загружаем ONNX-модель один раз при старте сервиса
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    state["session"] = ort.InferenceSession(
        MODEL_PATH, sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    if os.path.exists(REF_PATH):
        state["reference_means"] = np.load(REF_PATH)
    else:
        state["reference_means"] = np.random.normal(-0.4, 0.2, size=1000).astype(np.float32)
    state["recent_means"] = []
    yield
    state["session"] = None


app = FastAPI(
    title="Fashion-MNIST Inference & MLOps Service",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    image: List = Field(..., description="28x28 or 1x28x28 normalized float32 grayscale image in [-1.0, 1.0]")


class PredictResponse(BaseModel):
    predicted_class: int
    class_name: str
    confidence: float
    probabilities: List[float]
    latency_ms: float
    input_hash: str
    drift_alert: Optional[bool] = False


@app.get("/health")
def health():
    loaded = state["session"] is not None
    return {
        "status": "ok" if loaded else "unavailable",
        "model_loaded": loaded,
        "model_path": MODEL_PATH,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if state["session"] is None:
        raise HTTPException(status_code=503, detail="Model session not initialized.")

    t0 = time.perf_counter()
    try:
        tensor = validate_and_preprocess(req.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    input_hash = hashlib.sha256(tensor.tobytes()).hexdigest()[:16]
    logits = state["session"].run(None, {"input": tensor})[0]
    probs = softmax(logits)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    # Обновляем буфер наблюдений для мониторинга дрифта (окно последних 200 запросов)
    sample_mean = float(tensor.mean())
    state["recent_means"].append(sample_mean)
    if len(state["recent_means"]) > 200:
        state["recent_means"] = state["recent_means"][-200:]

    drift_alert = False
    if len(state["recent_means"]) >= 30 and state["reference_means"] is not None:
        drift_status = evaluate_drift(
            state["reference_means"], np.asarray(state["recent_means"], dtype=np.float32)
        )
        drift_alert = drift_status["drift_alert"]

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "prediction": pred_idx,
        "class_name": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "latency_ms": latency_ms,
        "input_mean": round(sample_mean, 4),
        "drift_alert": drift_alert,
    }
    log_request(log_entry)

    return PredictResponse(
        predicted_class=pred_idx,
        class_name=CLASS_NAMES[pred_idx],
        confidence=round(confidence, 4),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=latency_ms,
        input_hash=input_hash,
        drift_alert=drift_alert,
    )


@app.get("/drift")
def drift_report():
    if len(state["recent_means"]) < 10:
        return {"status": "insufficient_data", "n_recent": len(state["recent_means"])}
    return evaluate_drift(
        state["reference_means"], np.asarray(state["recent_means"], dtype=np.float32)
    )