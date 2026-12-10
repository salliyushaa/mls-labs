# Lab 3: Architectures and Their Costs

## 1. Goal
Implement three distinct neural network architectures—Multi-Layer Perceptron (MLP), Convolutional Neural Network (CNN), and Vision Transformer (Attention)—in PyTorch on the Fashion-MNIST dataset, compare hand-calculated FLOPs against automated profiling tools (`torchinfo` and `thop`), benchmark single-sample and batched inference latencies, and evaluate architectural cost-effectiveness using accuracy, parameter counts, and memory access patterns.

## 2. Method
- **Dataset & Preprocessing:** Loaded `torchvision.datasets.FashionMNIST` (`60,000` training and `10,000` test $28\times28$ grayscale images across `10` apparel classes). Applied `ToTensor()` and channel normalization `Normalize((0.2860,), (0.3530,))`. Split the official training set into `55,000` training and `5,000` validation samples (`seed=42`, `batch_size=128`).
- **Model Architectures:**
  - *MLP:* `Flatten(784) → Linear(784, 256) → ReLU → Linear(256, 128) → ReLU → Linear(128, 10)`.
  - *CNN:* `Conv2d(1, 16, k=3, pad=1) → ReLU → MaxPool2d(2) → Conv2d(16, 32, k=3, pad=1) → ReLU → MaxPool2d(2) → Flatten(1568) → Linear(1568, 10)`.
  - *Attention:* Partitioned $28\times28$ images into `16` non-overlapping $7\times7$ patches (`49` features each), projected to `d_model=64`, passed through `2` `TransformerEncoderLayer` blocks (`nhead=4`, `dim_feedforward=128`), mean-pooled across tokens, and classified via `Linear(64, 10)`.
- **Profiling & Training Protocol:** Counted parameters with `torchinfo.summary` and profiled full-network MACs/FLOPs with `thop.profile` ($1\text{ MAC} = 2\text{ FLOPs}$). Benchmarked CPU inference latency after warm-up using median timings over `100` runs (`batch_size=1`) and `20` runs (`batch_size=128`). Trained all models for `5` epochs using `Adam(lr=1e-3)` on `batch_size=128`.

## 3. Results

### Hand-Calculated Representative Layer FLOPs vs. `thop.profile`

Using Chapter 4 formulas ($1\text{ MAC} = 2\text{ FLOPs}$):
1. **MLP Representative Layer (`Linear(784, 256)`):**
   $$\text{FLOPs} = 2 \times 784 \times 256 = 401,408$$
2. **CNN Representative Layer (`Conv2d(16, 32, K=3)` on $14\times14$ feature map):**
   $$\text{FLOPs} = 2 \times 3 \times 3 \times 16 \times 32 \times 14 \times 14 = 1,806,336$$
3. **Attention Representative Block (1 Transformer Encoder Layer, $\text{seq}=16, d_{\text{model}}=64, d_{\text{ff}}=128$):**
   - QKV projections: $2 \times 16 \times 64 \times (3 \times 64) = 393,216$
   - Attention scores ($QK^\top$): $2 \times 16^2 \times 64 = 32,768$
   - Value weighting ($AV$): $2 \times 16^2 \times 64 = 32,768$
   - Output projection: $2 \times 16 \times 64 \times 64 = 131,072$
   - Feed-Forward Network ($64\to128\to64$): $2 \times (2 \times 16 \times 64 \times 128) = 524,288$
   - **Total for 1 Encoder Layer:** $1,114,112\text{ FLOPs}$

| Architecture | Parameters (`torchinfo`) | Representative Layer FLOPs (Hand) | Full Model MACs (`thop`) | Full Model FLOPs (`2 × MACs`) | Median Latency Batch 1 (ms) | Median Latency Batch 128 (ms) | Test Accuracy (5 Epochs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | 235,146 | 401,408 | 234,752 | 469,504 | 0.0202 | 0.0745 | 0.8776 |
| **CNN** | 20,490 | 1,806,336 | 1,031,744 | 2,063,488 | 0.0852 | 4.8105 | 0.8959 |
| **Attention** | 70,794 | 1,114,112 | 50,816 | 101,632 | 0.1499 | 4.2477 | 0.8397 |

**Explanation of Gap Between Hand-Calculated and `thop.profile` FLOPs:**
- **Scope & MAC convention:** Hand formulas evaluate a single representative layer in FLOPs, whereas `thop` sums across all hooked layers in MACs ($1\text{ MAC} = 2\text{ FLOPs}$). For MLP (`401,408` vs. `469,504` full FLOPs) and CNN (`1,806,336` vs. `2,063,488` full FLOPs), the difference matches the remaining smaller layers (`Linear(256,128)+Linear(128,10)` and `Conv2d(1,16)+Linear(1568,10)`).
- **Unregistered fused kernels in `nn.TransformerEncoderLayer`:** For Attention, `thop` reports only `101,632` FLOPs—far below our `1,114,112` FLOPs per layer—because PyTorch's `nn.MultiheadAttention` dispatches QKV projections and scaled dot-product attention directly to fused C++/ATen kernels (`F.scaled_dot_product_attention`) without invoking child `nn.Linear` modules, causing `thop` hooks to miss internal attention MACs alongside `LayerNorm` and `Softmax`.

![Architecture Trade-offs](results/tradeoff_plots.png)

## 4. Conclusions
1. **CNN achieves the best accuracy-per-parameter efficiency on visual data:** With only `20,490` parameters—over **$11\times$ smaller** than the MLP (`235,146`) and **$3.4\times$ smaller** than the Attention network (`70,794`)—the CNN reached the highest test accuracy (`0.8959` vs. `0.8776` and `0.8397`) because spatial weight sharing and local $3\times3$ inductive biases capture 2D garment edges effectively within 5 epochs.
2. **Parameter count alone misrepresents compute and latency cost:** Although the CNN uses the fewest parameters, sliding $3\times3$ kernels across $28\times28$ and $14\times14$ spatial grids generates `2.06M` FLOPs—over **$4.4\times$ more compute** than the `235k`-parameter MLP (`469.5k` FLOPs), explaining why the MLP achieves the lowest inference latency (`0.0202 ms` at batch 1 and `0.0745 ms` at batch 128).
3. **Memory access patterns and data reuse dictate batch scaling (Ch. 4.6–4.7):** Increasing batch size $128\times$ increased MLP latency by only **$3.7\times$** (`0.0202 ms` $\to$ `0.0745 ms`) because batching transforms memory-bandwidth-bound matrix-vector products into cache-friendly GEMMs that amortize weight loads; conversely, CNN latency scaled **$56.5\times$** (`0.0852 ms` $\to$ `4.8105 ms`) because activations scale linearly with batch size and saturate CPU L1/L2 cache capacity, while Attention suffered the worst single-sample latency (`0.1499 ms`) due to $O(\text{seq}^2)$ attention matrix materialization, `LayerNorm` reductions, and non-contiguous tensor transposes.