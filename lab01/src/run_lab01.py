import os
import random
import time
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def benchmark_model(name: str, model_fn, X_train, y_train, X_test, y_test, results_dir: str):
    # 1. Warm-up training run
    model = model_fn()
    model.fit(X_train, y_train)

    # 2. Timed training runs (5 runs, report median) + Peak RSS tracking
    train_times_ms = []
    peak_train_rss_mb = get_rss_mb()

    for _ in range(5):
        m = model_fn()
        rss_before = get_rss_mb()
        t0 = time.perf_counter()
        m.fit(X_train, y_train)
        t1 = time.perf_counter()
        rss_after = get_rss_mb()

        train_times_ms.append((t1 - t0) * 1000.0)
        peak_train_rss_mb = max(peak_train_rss_mb, rss_before, rss_after)

    median_train_ms = float(np.median(train_times_ms))

    # 3. Test Accuracy (4 decimals)
    y_pred = model.predict(X_test)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)

    # 4. Single-sample inference latency (1 warm-up + 100 runs, report median)
    single_sample = X_test[0:1]
    _ = model.predict(single_sample)  # warm-up

    inf_times_ms = []
    peak_inf_rss_mb = get_rss_mb()

    for _ in range(100):
        t0 = time.perf_counter()
        _ = model.predict(single_sample)
        t1 = time.perf_counter()
        inf_times_ms.append((t1 - t0) * 1000.0)
        peak_inf_rss_mb = max(peak_inf_rss_mb, get_rss_mb())

    median_inf_ms = float(np.median(inf_times_ms))

    # 5. Model serialization size via joblib
    # Also save as results/model.joblib per manual requirement
    generic_path = os.path.join(results_dir, "model.joblib")
    specific_path = os.path.join(results_dir, f"{name.lower()}_model.joblib")
    joblib.dump(model, generic_path)
    joblib.dump(model, specific_path)

    size_bytes = os.path.getsize(specific_path)
    size_kb = round(size_bytes / 1024.0, 2)

    return {
        "model": name,
        "test_accuracy": acc,
        "train_time_median_ms": round(median_train_ms, 4),
        "inference_latency_median_ms": round(median_inf_ms, 4),
        "model_size_bytes": size_bytes,
        "model_size_kb": size_kb,
        "peak_train_rss_mb": round(peak_train_rss_mb, 2),
        "peak_inf_rss_mb": round(peak_inf_rss_mb, 2),
    }


def main():
    set_seeds(42)
    results_dir = "lab01/results"
    os.makedirs(results_dir, exist_ok=True)

    # Load dataset & stratified 70/30 split
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    models = [
        ("LogisticRegression", lambda: LogisticRegression(max_iter=1000, random_state=42)),
        ("RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    metrics = []
    for name, fn in models:
        res = benchmark_model(name, fn, X_train, y_train, X_test, y_test, results_dir)
        metrics.append(res)

    df = pd.DataFrame(metrics)

    # Save baseline_accuracy.csv
    df[["model", "test_accuracy"]].to_csv(
        os.path.join(results_dir, "baseline_accuracy.csv"), index=False
    )
    # Save full system metrics
    df.to_csv(os.path.join(results_dir, "system_metrics.csv"), index=False)

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()