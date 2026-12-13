import json
import os
import sys
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("lab10/src"))
from app import app


def main():
    os.makedirs("lab10/results", exist_ok=True)
    data = np.load("lab10/results/test_1000.npz")["images"]

    with TestClient(app) as client:
        # 1. Отправляем 50 нормальных запросов (in-distribution)
        for i in range(50):
            resp = client.post("/predict", json={"image": data[i].tolist()})
            assert resp.status_code == 200
        normal_drift = client.get("/drift").json()
        print("Normal traffic drift status:", normal_drift)

        # 2. Симулируем ковариатный дрифт (сильное осветление / сдвиг яркости +0.75)
        for i in range(50, 150):
            shifted_img = np.clip(data[i] + 0.75, -1.0, 1.0)
            resp = client.post("/predict", json={"image": shifted_img.tolist()})
            assert resp.status_code == 200
        shifted_drift = client.get("/drift").json()
        print("Shifted traffic drift status:", shifted_drift)

    summary = {
        "normal_traffic": normal_drift,
        "shifted_traffic": shifted_drift,
    }
    with open("lab10/results/drift_simulation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved lab10/results/drift_simulation.json and logged alerts to lab10/logs/requests.jsonl")


if __name__ == "__main__":
    main()