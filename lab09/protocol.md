# Benchmark Protocol: Fashion-MNIST CNN Inference & CPU Acceleration (Lab 9)

## 1. Benchmark Components & Granularity (Reddi §12.4–12.5)
- **Workload & Model:** Compact 2-block Convolutional Neural Network (`FashionMNISTCNN`, 2 Conv2d + MaxPool2d + 2 Linear layers, FP32) trained on `Fashion-MNIST` (`28x28` grayscale images, `10` classes).
- **Target Granularity:**
  - Single-sample inference latency (`batch_size = 1`) for latency-sensitive interactive serving.
  - Batched inference throughput (`batch_size` $\in \{1, 2, 4, 8, 16, 32, 64, 128\}$) for throughput scaling analysis.
  - Synthetic micro-benchmarks (`GEMM` matrix multiplication and `element-wise vector addition`) for Roofline classification.
- **Metrics Reported:**
  - Latency percentiles: `p50` (median), `p95`, and `p99` (tail latency) in milliseconds (`ms`), plus mean and standard deviation (`mean ± std`).
  - Throughput: samples per second (`img/s`).
  - Hardware utilization: achieved `GFLOP/s`, achieved memory bandwidth (`GB/s`), parallel speedup ratio, and estimated energy (`kWh`) / carbon emissions (`kg CO2eq`).

## 2. Controlled Execution Environment
- **Hardware & OS:** Apple MacBook (Apple Silicon CPU), macOS, Python 3.12 (`PyTorch` CPU backend and `ONNX Runtime` `CPUExecutionProvider`).
- **System Isolation Conditions:**
  - Laptop connected to AC wall power (battery power-saving / thermal throttling disabled).
  - All non-essential user applications, browsers, and background sync tasks closed prior to execution.
  - Garbage collection and cache state stabilized between benchmark suites.
- **Determinism & Timing Method:**
  - Fixed random seed `42` across `random`, `numpy`, and `torch`.
  - High-resolution monotonic wall-clock timer `time.perf_counter()` wrapping strictly the forward pass (`torch.no_grad()` / `session.run()`), excluding data loading and disk I/O.
  - `Warm-up iterations = 10` (discarded from summary percentiles, recorded separately to quantify cold-start effects).
  - `Measured repetitions = 100` per configuration; multi-run repeatability assessed across `5` independent trials (`100` repetitions each) for framework comparison.