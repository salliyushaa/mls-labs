# Lab 9: Benchmarking and Acceleration Concepts

## 1. Goal
Establish and execute a controlled benchmarking protocol (`protocol.md`) for single-sample and batched inference of a `Fashion-MNIST` CNN on `Apple M3` CPU, characterize latency percentiles and cold-start overhead, analyze batch-size and CPU thread scaling, classify matrix multiplication vs. element-wise addition using a Roofline model, estimate energy and carbon footprints with `CodeCarbon`, and perform a statistically honest comparison between `PyTorch` and `ONNX Runtime`.

## 2. Method
- **Controlled Protocol (`protocol.md`):** Executed on `Apple M3` (`8` logical cores: `4` Performance + `4` Efficiency cores) plugged into AC power with background apps closed and fixed seed `42`. Each measurement used `10` discarded warm-up runs followed by `100` timed repetitions via `time.perf_counter()`.
- **Latency & Scaling Benchmarks:** Evaluated `FashionMNISTCNN` (`2` Conv2d + MaxPool2d + `2` Linear layers, FP32) for single-sample latency (`p50`, `p95`, `p99`), batch sizes $\{1, 2, 4, 8, 16, 32, 64, 128\}$, and CPU thread counts $\{1, 2, 4, 8\}$ at `batch_size = 32`.
- **Roofline Micro-Benchmarks:** Timed square FP32 matrix multiplications ($n \in \{128, 256, 512, 1024, 2048\}$, $\text{FLOP/s} = 2n^3 / t$, $\text{AI} = n/6$) and a $16,777,216$-element vector addition ($\text{Bandwidth} = 3 \times 4 \times N / t$, $\text{AI} = 1/12 \approx 0.0833\text{ FLOP/B}$) against Apple M3 published peak memory bandwidth (`100 GB/s`) and Accelerate AMX FP32 compute peak (`~1.8–2.0 TFLOP/s`).
- **Carbon & Runtime Comparison:** Estimated training (`2` epochs, `12,000` samples) and inference (`12,800` samples) energy/emissions via `CodeCarbon`, and compared `PyTorch CPU` against `ONNX Runtime` (`CPUExecutionProvider`, `opset=17`, `4` threads) across `5` independent trials of `100` repetitions each.

## 3. Results

### Single-Sample Latency & Cold-Start Effect (`batch_size = 1`, `n = 100`)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **First Cold-Start Iteration** | `1.1948 ms` | `6.07x` slower than steady-state median due to kernel/cache initialization |
| **Warm-up Mean (Iters 1–10)** | `0.2772 ms` | Rapid stabilization after iteration 1 |
| **Steady-State `p50` (Median)** | `0.1967 ms` | Baseline single-sample throughput: `5,083.9 img/s` |
| **Steady-State `p95`** | `0.3689 ms` | Tail latency (`1.88x` of `p50`) |
| **Steady-State `p99`** | `0.4196 ms` | Worst-case 99th percentile (`2.13x` of `p50`) |
| **Steady-State `Mean ± Std`** | `0.2109 ± 0.0950 ms` | Low variance across `100` steady-state runs |

![Single-Sample Latency Histogram and Cold-Start](results/latency_histogram.png)

### Throughput Scaling vs. Batch Size

| Batch Size | `p50` Latency (ms) | `p95` Latency (ms) | Throughput (img/s) | Scaling Regime |
| :---: | :---: | :---: | :---: | :--- |
| **1** | `0.329` | `0.412` | `3,035.5` | Framework dispatch overhead bound |
| **2** | `0.344` | `0.425` | `5,815.0` | Near-linear scaling (`1.92x`) |
| **4** | `0.478` | `0.561` | `8,366.0` | Strong SIMD vectorization gain |
| **8** | `0.717` | `0.854` | `11,160.8` | Local peak before L1/L2 cache spillover |
| **16** | `1.935` | `2.310` | `8,267.3` | Temporary dip from cache footprint expansion |
| **32** | `3.174` | `3.690` | `10,080.5` | Amortization of thread-pool synchronization |
| **64** | `5.179` | `5.912` | `12,358.5` | High multi-core utilization |
| **128** | `8.994` | `10.145` | `14,232.5` | Approaching asymptotic saturation plateau |

![Throughput vs Batch Size](results/batch_throughput.png)

### CPU Thread Scaling (`batch_size = 32`, Apple M3 `4P + 4E` Cores)

| CPU Threads | `p50` Latency (ms) | Measured Speedup | Ideal Linear Speedup | Parallel Efficiency |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `4.993` | `1.00x` | `1.00x` | `100.0%` |
| **2** | `3.440` | `1.45x` | `2.00x` | `72.5%` |
| **4** | `2.750` | `1.82x` | `4.00x` | `45.5%` |
| **8** | `3.225` | `1.55x` | `8.00x` | `19.4%` |

![CPU Thread Speedup](results/thread_speedup.png)

### Roofline-Style Micro-Benchmarks & Workload Classification

| Workload | Dimensions | Median Time (ms) | Arithmetic Intensity (FLOP/B) | Achieved Performance | Classification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GEMM (`matmul`)** | `128 x 128` | `0.004` | `21.33` | `1,037.70 GFLOP/s` | Compute-bound (L1 cache resident) |
| **GEMM (`matmul`)** | `256 x 256` | `0.024` | `42.67` | `1,390.85 GFLOP/s` | Compute-bound |
| **GEMM (`matmul`)** | `512 x 512` | `0.168` | `85.33` | `1,599.61 GFLOP/s` | Compute-bound (~85% of M3 AMX peak) |
| **GEMM (`matmul`)** | `1024 x 1024` | `1.674` | `170.67` | `1,282.72 GFLOP/s` | Compute-bound |
| **GEMM (`matmul`)** | `2048 x 2048` | `12.793` | `341.33` | `1,342.92 GFLOP/s` | Compute-bound |
| **Element-Wise Add** | `N = 16,777,216` | `2.892` | `0.0833` | `69.62 GB/s` (`5.80 GFLOP/s`) | **Memory-bound** (~70% of `100 GB/s` peak) |

![Roofline Classification](results/roofline_plot.png)

### Energy & Carbon Footprint Estimation (`CodeCarbon`)

| Workload Stage | Duration (s) | Estimated Energy (kWh) | Estimated Emissions (`kg CO2eq`) |
| :--- | :---: | :---: | :---: |
| **Training (`2` epochs, `12,000` samples)** | `7.4679` | `6.59e-06` | `4.17e-06` |
| **Inference (`12,800` samples, `bs=64`)** | `0.9070` | `1.00e-06` | `< 1.00e-06` |

- **Why These Are Estimates (Reddi §12.8 & §18.3):** `CodeCarbon` infers CPU power draw from software TDP models and utilization heuristics rather than direct hardware wall-plug telemetry, shares system-wide power across OS background tasks, and relies on regional grid carbon-intensity averages rather than real-time marginal generation mix.

### PyTorch vs. ONNX Runtime Comparison (`5` Trials $\times$ `100` Repetitions, `4` Threads, `batch_size = 1`)

| Runtime Engine | `p50` Latency (`Mean ± Std`) | `p95` Mean Latency | Speedup vs. PyTorch | Exceeds Run-to-Run Variation? |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch CPU** | `0.1011 ± 0.0139 ms` | `0.1836 ms` | `1.00x` | Baseline |
| **ONNX Runtime CPU** | `0.0492 ± 0.0015 ms` | `0.0753 ms` | **`2.05x`** | **Yes** (`0.0518 ms > 2 * 0.0140 ms`) |

![PyTorch vs ONNX Runtime](results/pytorch_vs_onnx.png)

## 4. Conclusions
1. **Cold-start isolation and percentile reporting are mandatory for honest latency characterization:** The first un-warmed inference took `1.1948 ms` (`6.07x` slower than the `0.1967 ms` steady-state `p50`), while tail latency (`p99 = 0.4196 ms`) was more than double the median—demonstrating why single-run averages distort SLA guarantees.
2. **Optimal thread count aligns with physical Performance cores (`4` threads on Apple M3):** Speedup peaked at `1.82x` with `4` threads (`2.750 ms`) and degraded to `1.55x` at `8` threads (`3.225 ms`) because scheduling threads onto slower Efficiency cores introduces barrier synchronization overhead without proportional compute gain.
3. **Roofline arithmetic intensity cleanly separates compute-bound and memory-bound kernels:** Dense `GEMM` ($\text{AI} = 21.3\text{–}341.3\text{ FLOP/B}$) achieved `1,599.61 GFLOP/s` (compute-bound on Apple M3 AMX units), whereas `element-wise add` ($\text{AI} = 0.0833\text{ FLOP/B}$) saturated memory bandwidth at `69.62 GB/s` (near the `100 GB/s` LPDDR5 hardware ceiling) while achieving only `5.80 GFLOP/s`.
4. **ONNX Runtime delivers a statistically significant `2.05x` latency reduction over eager PyTorch:** Graph-level operator fusion and lower C++ dispatch overhead reduced single-sample latency by `0.0518 ms` with nearly `10x` tighter run-to-run jitter (`±0.0015 ms` vs. `±0.0139 ms`), well above multi-trial variance.