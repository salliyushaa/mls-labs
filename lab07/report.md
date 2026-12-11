# Lab 7: Compression: Pruning and Distillation

## 1. Goal
Train an oversized (~1.25M-parameter) baseline CNN on Fashion-MNIST, evaluate unstructured magnitude pruning (global and layer-wise) alongside structured $L_2$ filter pruning across sparsity levels, distill knowledge into a compact ~106k-parameter student network ($T=4, \alpha=0.5$), and synthesize trade-offs across the Chapter 9 efficiency pillars (Data, Model, Compute, and Energy).

## 2. Method
- **Dataset & Baseline Teacher:** Trained an oversized 4-convolution, 2-linear CNN (`1,245,546` parameters, `118,067,328` FLOPs) on normalized Fashion-MNIST (`60,000` train / `10,000` test, `batch_size=256`) for `6` epochs with `Adam(lr=1e-3)`.
- **Magnitude & Structured Pruning:**
  - *Unstructured Pruning:* Ranked weights by absolute magnitude $|w|$ globally and per layer at target sparsities $\{0, 0.25, 0.50, 0.75, 0.90, 0.95\}$, zeroed masked weights, and fine-tuned for `3` epochs (`lr=5e-4`) with fixed binary masks. Compared dense PyTorch `.pt` disk size against compressed `scipy.sparse` CSR `.npz` storage.
  - *Structured Filter Pruning:* Ranked convolutional output channels by $L_2$ norm at $\{10\%, 25\%, 50\%\}$, physically rebuilt narrower layer tensors, and fine-tuned for `3` epochs (`lr=5e-4`).
- **Knowledge Distillation:** Trained a compact `StudentCNN` (`105,866` parameters, `2,234,112` FLOPs) for `6` epochs both standalone (cross-entropy on hard labels) and via teacher-guided distillation using temperature $T = 4$ and $\alpha = 0.5$.
- **Profiling Protocol:** Measured median batch-1 dense CPU latency over `100` runs after warm-up, profiled FLOPs via `thop`, and estimated inference energy (Wh) across 5 full test-set passes ($E = P_{\text{CPU}} \cdot t$ at $10\text{ W}$ nominal CPU power).

## 3. Results

### Unstructured Magnitude Pruning: Accuracy, Disk Size & Latency

| Mode | Target Sparsity | Test Accuracy | Dense Size (KB) | Sparse CSR Size (KB) | Median Latency B=1 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 0.00 | 0.9239 | 4869.64 | 4620.89 | 0.4314 |
| **Global** | 0.25 | 0.9298 | 4869.64 | 4309.80 | 0.3601 |
| **Global** | 0.50 | 0.9320 | 4869.64 | 2967.40 | 0.5402 |
| **Global** | 0.75 | 0.9301 | 4869.64 | 1496.00 | 0.5741 |
| **Global** | 0.90 | 0.9314 | 4869.64 | 614.23 | 0.5343 |
| **Global** | 0.95 | 0.9263 | 4869.64 | 319.90 | 0.4117 |
| **Layer-wise** | 0.25 | 0.9296 | 4869.64 | 4328.10 | 0.5011 |
| **Layer-wise** | 0.50 | 0.9322 | 4869.64 | 3038.10 | 0.4263 |
| **Layer-wise** | 0.75 | 0.9295 | 4869.64 | 1554.60 | 0.3706 |
| **Layer-wise** | 0.90 | 0.9144 | 4869.64 | 641.90 | 0.4803 |
| **Layer-wise** | 0.95 | 0.8597 | 4869.64 | 329.90 | 0.5695 |

### Structured $L_2$ Filter Pruning

| Filter Prune Ratio | Active Parameters | Test Accuracy | Dense Size (KB) | FLOPs | Median Latency B=1 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0% (Baseline)** | 1,245,546 | 0.9239 | 4869.64 | 118,067,328 | 0.4314 |
| **10%** | 1,098,141 | 0.9323 | 4293.60 | 95,436,032 | 0.5250 |
| **25%** | 889,674 | 0.9301 | 3479.40 | 66,772,992 | 0.3359 |
| **50%** | 563,754 | 0.9296 | 2206.35 | 30,133,888 | 0.1768 |

![Accuracy vs Sparsity Curves](results/sparsity_curves.png)

### Knowledge Distillation Comparison ($T = 4, \alpha = 0.5$)

| Model Variant | Parameters | Test Accuracy | Dense Size (KB) | FLOPs | Median Latency B=1 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Oversized Teacher CNN** | 1,245,546 | 0.9239 | 4869.64 | 118,067,328 | 0.4314 |
| **Student CNN (Plain CE, No Teacher)** | 105,866 | 0.8989 | 416.70 | 2,234,112 | 0.0663 |
| **Student CNN (Distilled, $T=4, \alpha=0.5$)** | 105,866 | 0.8962 | 416.66 | 2,234,112 | 0.0709 |

### Chapter 9 Efficiency Pillars Summary

| Model Variant | Data Pillar | Model Pillar (Params & Size) | Compute Pillar (FLOPs & Latency) | Energy Pillar (5x Test Set, Wh) | Test Accuracy |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Baseline Teacher CNN** | Fashion-MNIST $28\times28$ (1ch) | `1,245,546` params \| `4869.64 KB` | `118,067,328` FLOPs \| `0.4314 ms` | 0.047077 | 0.9239 |
| **Unstructured Pruned (90% Global)** | Fashion-MNIST $28\times28$ (1ch) | `124,554` nz \| `614.23 KB` (sparse) | `118,067,328` dense FLOPs \| `0.5343 ms` | 0.046272 | 0.9314 |
| **Structured Pruned (50% Filters)** | Fashion-MNIST $28\times28$ (1ch) | `563,754` params \| `2206.35 KB` | `30,133,888` FLOPs \| `0.1768 ms` | 0.022844 | 0.9296 |
| **Distilled Student CNN (~106k)** | Fashion-MNIST + Soft Logits ($T=4$) | `105,866` params \| `416.66 KB` | `2,234,112` FLOPs \| `0.0709 ms` | 0.009571 | 0.8962 |

## 4. Conclusions
1. **Unstructured sparsity reduces compressed disk size but does not speed up dense CPU kernels:** At 90% global sparsity, compressed CSR storage shrank nearly **$8\times$** (`4869.64 KB` $\to$ `614.23 KB`), yet dense `.pt` size (`4869.64 KB`) and batch-1 CPU latency (`0.5343 ms` vs. `0.4314 ms`) remained unaccelerated because standard dense BLAS/ATen convolution kernels still execute full tensor dimensions and multiply masked zeros; in contrast, 50% structured filter pruning physically narrowed channel dimensions, cutting FLOPs nearly **$4\times$** (`118.1M` $\to$ `30.1M`) and speeding up CPU inference **$2.44\times$** (`0.4314 ms` $\to$ `0.1768 ms`) while improving accuracy to `0.9296`.
2. **Global magnitude pruning preserves accuracy far better than layer-wise pruning at extreme sparsity:** Up to 75% sparsity, both methods maintained ~`0.930` accuracy (acting as mild regularization on the over-parameterized teacher), but at 95% sparsity global pruning retained `0.9263` accuracy whereas uniform layer-wise pruning collapsed to `0.8597` because forcing 95% sparsity onto small early convolutional layers (`conv1`) destroys low-level edge detectors.
3. **Architectural downsizing and distillation deliver order-of-magnitude compute and energy savings:** Shrinking the architecture from `1.25M` to `105.9k` parameters (`11.8x` smaller) reduced FLOPs by **$52.8\times$** (`118.1M` $\to$ `2.23M`), cut batch-1 latency by **$6.1\times$** (`0.4314 ms` $\to$ `0.0709 ms`), and reduced inference energy by **$4.9\times$** (`0.0471 Wh` $\to$ `0.0096 Wh`) while retaining ~`89.6%–89.9%` accuracy (with plain cross-entropy slightly ahead of $T=4$ distillation over a short 6-epoch budget because softened teacher targets reduce early gradient magnitudes).