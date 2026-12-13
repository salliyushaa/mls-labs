# Lab 10: Deployment and MLOps

## 1. Goal
Package the trained `Fashion-MNIST` CNN into a production-ready `FastAPI` inference service (`ONNX Runtime` backend), verify correctness and quality gates via automated unit, API, and regression tests in `GitHub Actions` CI, benchmark online latency under concurrent `Locust` load against offline `Lab 9` measurements, and implement structured request logging, statistical drift detection (`KS test` & `PSI`), a retraining policy, and hidden technical debt analysis.

## 2. Method
- **Model Artifact & Schemas:** Exported `FashionMNISTCNN` to `results/fashion_mnist_model.onnx` (`opset=17`).
  - *Input Schema:* JSON payload `{"image": ...}` containing a `28x28` or `1x28x28` `float32` grayscale array normalized to `[-1.0, 1.0]`.
  - *Output Schema:* Predicted class index (`0..9`), human-readable label, confidence score, `10` softmax class probabilities, `latency_ms`, `16`-char SHA256 `input_hash`, and `drift_alert` flag.
- **FastAPI Serving (`src/app.py`):** Loads the `ONNX Runtime` session once during FastAPI `lifespan` startup; exposes `GET /health`, `POST /predict` (strict shape, finiteness, and `[-1.0, 1.0]` range validation returning HTTP `400` on invalid input), and `GET /drift`.
- **Automated Testing & CI (`tests/test_service.py`, `.github/workflows/ci.yml`):** Implemented `11` `pytest` checks covering preprocessing unit tests, `TestClient` API contract tests, drift trigger verification, and a regression gate requiring accuracy $\ge 0.8810$ (`baseline 0.9010 - 0.02`) on `1,000` fixed test images.
- **Online Load Testing (`src/locustfile.py`):** Simulated `1`, `10`, `50`, and `100` concurrent users (`10s` per stage) against `uvicorn` (`1` worker) on `127.0.0.1:8000`.
- **Observability & Drift Detection (`src/simulate_drift.py`):** Logged every request to `logs/requests.jsonl` and monitored rolling `200`-sample input brightness against the `1,000`-sample reference using two-sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`) and Population Stability Index (`PSI`), triggering an alert when $p < 0.01$ or $\text{PSI} > 0.2$.

## 3. Results

### Test Suite & GitHub Actions CI
- **Local & CI Verification:** All `11/11` `pytest` tests passed in `0.98s`, confirming `0.9010` accuracy on the fixed `1,000`-sample regression benchmark (`threshold = 0.8810`).
- **CI Failure & Recovery Demonstration:** Raising `regression_threshold` to `0.9500` deliberately failed the GitHub Actions `test-and-regression` job (`AssertionError: Regression check failed: accuracy 0.9010 < threshold 0.9500`), blocking bad model promotion; restoring `0.8810` returned the workflow to green (`passing`).

### Online Load Testing (`Locust` `/predict` vs. `Lab 9` Offline Baseline)

| Concurrency (Users) | Total `/predict` Requests | Failure Rate | `p50` Latency (ms) | `p95` Latency (ms) | `p99` Latency (ms) | Throughput (req/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Offline ONNX (Lab 9)** | `100` (in-process) | `0.00%` | `0.0492` | `0.0753` | — | `20,325.2` |
| **1 User (Online)** | `1,590` | `0.00%` | `2.0` | `2.0` | `3.0` | `164.68` |
| **10 Users (Online)** | `7,125` | `0.00%` | `10.0` | `14.0` | `19.0` | `719.17` |
| **50 Users (Online)** | `8,501` | `0.00%` | `52.0` | `72.0` | `85.0` | **`857.44`** |
| **100 Users (Online)** | `7,959` | `0.00%` | `110.0` | `140.0` | `160.0` | `803.20` |

- **Comparison with Lab 9 Offline Numbers:** Even at `1` concurrent user, online `p50` latency (`2.0 ms`) is ~`40x` higher than raw in-process `ONNX Runtime` inference (`0.0492 ms`) because HTTP transport, JSON parsing of `784` floats, Pydantic validation, and synchronous disk logging dominate total request time. Server throughput saturates around `50` concurrent users (`857.44 req/s`), beyond which `100` concurrent users queue behind the single `uvicorn` worker, doubling `p50` latency (`52 ms` $\to$ `110 ms`) without increasing throughput.

### Request Logging & Drift Detection (`logs/requests.jsonl` & `results/drift_simulation.json`)

| Traffic Regime | Window Size ($n$) | KS Statistic | KS $p$-value | PSI | Alert Triggered (`p < 0.01` or `PSI > 0.2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **In-Distribution Traffic** | `50` | `0.1300` | `0.368244` | `0.1252` | `False` (Normal) |
| **Simulated Covariate Shift (`+0.75`)** | `150` | `0.5627` | `< 0.0001` | `1.7148` | **`True` (DRIFT ALERT)** |

- **Sample Log Record (`logs/requests.jsonl`):**
  `{"timestamp": "2026-12-13T17:35:10.412Z", "input_hash": "a94f1c8e02b7d310", "prediction": 9, "class_name": "Ankle boot", "confidence": 0.9942, "latency_ms": 0.412, "input_mean": 0.3184, "drift_alert": true}`

### Retraining Trigger Policy
Automated model retraining and candidate validation are triggered if **either** of the following conditions is met:
1. **Sustained Covariate Drift:** The production drift detector reports `drift_alert = True` ($p < 0.01$ or $\text{PSI} > 0.2$) across **3 consecutive daily evaluation windows** (preventing false triggers from transient traffic spikes).
2. **Label/Performance Degradation:** Delayed ground-truth evaluation (audited weekly on stratified human-labeled production samples) shows top-1 accuracy dropping by **more than 5 percentage points** below the `0.9010` baseline (`< 0.8510`).
Retrained candidates must pass all `pytest` unit, API, and regression gates in CI before replacing `fashion_mnist_model.onnx`.

### Hidden Technical Debt Analysis (Reddi Ch. 13)
1. **Configuration & Normalization Coupling (Pipeline Jungle / Glue Code):** The serving API expects clients to pre-normalize pixel values to `[-1.0, 1.0]` using training-time constants (`mean=0.5, std=0.5`) hardcoded separately in `prepare_model.py` and `app.py`. Any future change to training preprocessing (e.g., per-channel ImageNet normalization) without synchronized schema versioning would silently degrade production accuracy while still passing shape/range checks.
2. **Synchronous File-Based Observability & In-Memory State:** `app.py` appends JSON lines synchronously to local disk (`logs/requests.jsonl`) on the critical inference path and stores the rolling `200`-sample drift buffer in process memory. Under multi-worker deployment (`uvicorn --workers 4`), each worker maintains an isolated, inconsistent drift window and suffers disk I/O contention under high concurrency.

## 4. Conclusions
1. **Serving overhead far exceeds raw model compute:** While `ONNX Runtime` executes the CNN forward pass in `0.0492 ms`, end-to-end HTTP serving adds ~`1.95 ms` of serialization and I/O overhead at `1` user and queues above `50` concurrent users (`857.44 req/s` peak), highlighting the importance of binary protocols (gRPC/Protobuf) and asynchronous log shipping for high-QPS systems.
2. **Automated CI regression gates and statistical drift monitors prevent silent failures:** Combining deterministic `TestClient` validation, a `1,000`-sample accuracy floor (`0.8810`), and `KS + PSI` distribution checks (`PSI = 1.7148` under covariate shift) provides end-to-end protection against both broken deployments and post-deployment data drift.