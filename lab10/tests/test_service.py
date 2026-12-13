import json
import os
import sys
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("lab10/src"))
from app import app, compute_psi, evaluate_drift, softmax, validate_and_preprocess


# 1. Unit-тесты препроцессинга и вспомогательных функций
def test_preprocessing_valid_shapes():
    img_2d = np.zeros((28, 28), dtype=np.float32)
    out_2d = validate_and_preprocess(img_2d)
    assert out_2d.shape == (1, 1, 28, 28)
    assert out_2d.dtype == np.float32

    img_3d = np.ones((1, 28, 28), dtype=np.float32) * -0.5
    out_3d = validate_and_preprocess(img_3d)
    assert out_3d.shape == (1, 1, 28, 28)


def test_preprocessing_invalid_shape_raises():
    with pytest.raises(ValueError, match="Invalid input shape"):
        validate_and_preprocess(np.zeros((32, 32), dtype=np.float32))


def test_preprocessing_out_of_range_raises():
    # Ненормализованные пиксели [0..255] должны отклоняться
    with pytest.raises(ValueError, match="out of normalized range"):
        validate_and_preprocess(np.full((28, 28), 255.0, dtype=np.float32))


def test_preprocessing_nan_raises():
    bad = np.zeros((28, 28), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_and_preprocess(bad)


def test_softmax_sums_to_one():
    probs = softmax(np.array([[2.0, 1.0, 0.1]], dtype=np.float32))
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)


# 2. API-тесты через FastAPI TestClient
def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_predict_valid_request():
    with TestClient(app) as client:
        sample = np.zeros((28, 28), dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": sample})
        assert resp.status_code == 200
        body = resp.json()
        assert 0 <= body["predicted_class"] <= 9
        assert len(body["probabilities"]) == 10
        assert np.isclose(sum(body["probabilities"]), 1.0, atol=1e-4)
        assert len(body["input_hash"]) == 16


def test_predict_invalid_shape_returns_400():
    with TestClient(app) as client:
        bad_sample = np.zeros((14, 14), dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": bad_sample})
        assert resp.status_code == 400
        assert "Invalid input shape" in resp.json()["detail"]


def test_predict_out_of_range_returns_400():
    with TestClient(app) as client:
        bad_sample = np.full((28, 28), 5.0, dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": bad_sample})
        assert resp.status_code == 400
        assert "out of normalized range" in resp.json()["detail"]


# 3. Регрессионный тест качества на фиксированных 1,000 тестовых изображениях
def test_regression_accuracy_on_1000_samples():
    data = np.load("lab10/results/test_1000.npz")
    images = data["images"]
    labels = data["labels"]

    with open("lab10/results/model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    threshold = float(meta["regression_threshold"])

    with TestClient(app) as client:
        from app import state
        logits = state["session"].run(None, {"input": images[:, None, :, :]})[0]
        preds = np.argmax(logits, axis=1)
        accuracy = float(np.mean(preds == labels))

    assert accuracy >= threshold, (
        f"Regression check failed: accuracy {accuracy:.4f} < threshold {threshold:.4f}"
    )


# 4. Проверка логики детекции дрифта
def test_drift_detection_triggers_on_shifted_distribution():
    ref = np.load("lab10/results/reference_means.npy")
    shifted = np.clip(ref + 0.65, -1.0, 1.0)
    res = evaluate_drift(ref, shifted)
    assert res["drift_alert"] is True
    assert res["ks_p_value"] < 0.01 or res["psi"] > 0.2
    assert compute_psi(ref, shifted) > 0.2