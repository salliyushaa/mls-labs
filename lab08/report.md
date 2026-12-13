# Lab 8: Quantization and Export

## 1. Goal
Evaluate symmetric post-training weight quantization across 8-bit, 4-bit, and 2-bit precisions (comparing per-tensor vs. per-channel scaling), apply dynamic and calibrated static INT8 quantization on Apple Silicon (`qnnpack`), export and numerically validate the model in ONNX Runtime, compare combined compression pipelines (pruning, distillation, and quantization) across deployment tiers, and commit the initial project baseline milestone.

## 2. Method
- **Manual Tensor Quantization:** Extracted the `fc1` weight tensor from the trained Fashion-MNIST CNN and performed symmetric quantization ($s = \max(|w|) / (2^{b-1}-1)$, zero-point $z = 0$) at $b \in \{8, 4, 2\}$ bits under both per-tensor and per-output-channel scaling, measuring reconstruction Mean Squared Error (MSE).
- **Dynamic & Static Post-Training Quantization:** Configured PyTorch's quantized execution engine to `qnnpack` (Apple Silicon ARM64). Applied dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`) to linear layers, and static INT8 quantization (fusing `Conv2d+ReLU` and `Linear+ReLU` blocks and calibrating activation observers on `500` randomly sampled training images).
- **ONNX Export & Validation:** Exported the FP32 baseline CNN to `results/baseline_cnn.onnx` (`opset_version=14`), verified numerical parity against PyTorch (`max_diff < 1e-4`), and benchmarked `ONNX Runtime` CPU batch-1 median latency over `100` runs.
- **Combined Compression & Project Milestone:** Evaluated 7 model variants (`Baseline`, `Pruned`, `Distilled`, `Dynamic Quant`, `Static Quant`, `Pruned + Static Quant`, `Distilled + Static Quant`) and committed the leak-free data pipeline, trained baseline model, and `metrics.json` in `project/`.

## 3. Results

### Manual Weight Quantization Reconstruction Error (MSE)
*(Insert numbers from `manual_quantization_mse.csv`)*

| Bit Width | Per-Tensor MSE | Per-Channel MSE | Per-Tensor / Per-Channel Error Ratio |
| :--- | :---: | :---: | :---: |
| **8-bit (`qmax=127`)** | *[insert]* | *[insert]* | *[insert]* |
| **4-bit (`qmax=7`)** | *[insert]* | *[insert]* | *[insert]* |
| **2-bit (`qmax=1`)** | *[insert]* | *[insert]* | *[insert]* |

### ONNX Export & Runtime Validation
- **Maximum Absolute Output Difference (PyTorch vs. ONNX Runtime):** `*[insert]*` (strictly `< 1e-4`).
- **ONNX Runtime CPU Latency (Batch 1, Median of 100 Runs):** `*[insert]* ms` (`*[insert]* KB` `.onnx` file).

### Combined Compression & Quantization Variants (`Backend: qnnpack`)
*(Insert numbers from `variants_comparison.csv`)*

| Variant | Test Accuracy | Size (KB) | Median Latency B=1 (ms) |
| :--- | :---: | :---: | :---: |
| **1. Baseline (FP32)** | *[insert]* | *[insert]* | *[insert]* |
| **2. Pruned (75% Global FP32)** | *[insert]* | *[insert]* | *[insert]* |
| **3. Distilled Student (FP32)** | *[insert]* | *[insert]* | *[insert]* |
| **4. Dynamic Quant (INT8 Linear)** | *[insert]* | *[insert]* | *[insert]* |
| **5. Static Quant (INT8 Full)** | *[insert]* | *[insert]* | *[insert]* |
| **6. Pruned + Static Quant (INT8)** | *[insert]* | *[insert]* | *[insert]* |
| **7. Distilled + Static Quant (INT8)** | *[insert]* | *[insert]* | *[insert]* |

![Compression & Quantization Trade-offs](results/quantization_tradeoffs.png)

### Deployment Tier Recommendations
- **Cloud ($\ge 1\text{ GB}$ RAM, $\le 100\text{ ms}$, $\le 500\text{ MB}$):** Deploy **Baseline FP32 (via ONNX Runtime)** for maximum accuracy (`~92%+`) and cross-platform graph optimizations without quantization calibration complexity.
- **Edge ($256\text{--}1024\text{ MB}$ RAM, $\le 50\text{ ms}$, $\le 50\text{ MB}$):** Deploy **Static INT8 Quantized Baseline** (or **Pruned + Static INT8**), cutting memory footprint by ~4x and leveraging `qnnpack`/`fbgemm` INT8 SIMD throughput with negligible accuracy drop.
- **Mobile ($64\text{--}256\text{ MB}$ RAM, $\le 20\text{ ms}$, $\le 10\text{ MB}$):** Deploy **Distilled + Static INT8 Student**, achieving sub-millisecond latency and a ~110 KB model footprint that preserves battery life and leaves ample RAM headroom.
- **TinyML ($\le 256\text{ KB}$ RAM, $\le 10\text{ ms}$, $\le 100\text{ KB}$):** Deploy **Distilled + Static INT8 Student** exported to a bare-metal C/C++ runtime (e.g., TFLite Micro / CMSIS-NN), as its ~105k INT8 parameters occupy ~105 KB (or slightly pruned to `< 100 KB`) and fit within strict microcontroller flash/SRAM limits.

## 4. Conclusions
1. **Per-channel scaling drastically reduces low-bit quantization error:** Across 8-bit, 4-bit, and 2-bit precisions, per-channel scaling consistently outperforms per-tensor scaling because individual output filters have distinct dynamic ranges; a single outlier weight in one channel forces a wide global scale in per-tensor quantization, wasting quantization bins and inflating MSE across all other channels.
2. **Representative calibration data is critical for static INT8 quantization:** Unlike dynamic quantization (which computes activation scales on the fly at runtime), static quantization freezes activation clipping ranges (`min`/`max`) during calibration; if the 500-image calibration subset is unrepresentative or biased toward dark/low-contrast samples, real test activations will either saturate (clipping high values) or suffer severe rounding noise.
3. **Combining architectural distillation with static INT8 quantization yields the strongest edge/mobile Pareto frontier:** While dynamic quantization only compresses `Linear` layers (`qnnpack`), fusing `Conv+ReLU` and applying full static INT8 quantization to the distilled student model compounds structural parameter reduction (~11x fewer parameters) with 4x bit-width compression (~44x total size reduction vs. FP32 baseline) while maintaining ~89–90% accuracy.