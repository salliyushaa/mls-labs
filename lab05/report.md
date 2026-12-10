# Lab 5: Frameworks and Automatic Differentiation

## 1. Goal
Implement a scalar reverse-mode automatic differentiation (`Value`) engine from scratch, validate its analytical gradients against PyTorch autograd and numerical finite differences, benchmark scalar Python backpropagation against vectorized PyTorch execution on the `make_moons` dataset, and analyze PyTorch graph tracing/compilation and non-contiguous tensor memory overheads.

## 2. Method
- **Scalar Autograd Engine (`Value`):** Implemented a computation graph node storing `data`, `grad`, parent references (`_prev`), and local chain-rule closures (`_backward`) supporting addition, multiplication, exponentiation, `ReLU`, `sigmoid`, and `log`. Reverse-mode backpropagation performs a depth-first topological sort, initializes the output gradient to `1.0`, and traverses nodes in reverse topological order while accumulating gradients (`+=`) across shared branches.
- **Gradient Verification:** Evaluated $f(a, b, c) = \sum \text{ReLU}((a \cdot b + c)^2)$ on 4-element vectors and verified all 12 scalar partial derivatives against PyTorch `autograd` and central numerical finite differences ($\epsilon = 10^{-6}$).
- **Training Speed Comparison (`make_moons`):** Generated `1,000` samples (`noise=0.1`, `random_state=42`, stratified `70/30` split) and trained a $2 \to 8 \to 1$ MLP (`ReLU` hidden activation, `Sigmoid` output, Binary Cross-Entropy loss, `SGD lr=0.1`, `15` epochs on `200` training samples). Reported median wall-clock training time across `5` timed runs after `1` warm-up run.
- **Execution Modes & Tensor Contiguity:** Inspected the TorchScript IR graph of a 3-layer MLP (`64 -> 128 -> 128 -> 10`), compared median inference latency (`100` runs after warm-up, `batch_size=256`) across Eager mode and `torch.jit.trace` (with fallback from `torch.compile`, which raises `RuntimeError` under Python 3.12 in PyTorch 2.3), and benchmarked element-wise + reshape reduction latency on contiguous (`stride=(1024, 1)`) versus transposed non-contiguous (`stride=(1, 1024)`) $1024\times1024$ tensors.

## 3. Results

### Autograd Verification
- **Expression:** `((a * b + c) ** 2).relu().sum()`
- **Maximum Absolute Difference (Custom `Value` vs. PyTorch & Numerical):** `5.66e-10` (strictly `< 1e-6` across all 12 scalar inputs).

### Training Benchmark: Custom Scalar Engine vs. PyTorch (`make_moons`, Median of `5` Runs)

| Framework / Execution Engine | Median Train Time (ms) | Test Accuracy | Relative Slowdown vs. PyTorch |
| :--- | :---: | :---: | :---: |
| **Custom Scalar Value Engine (Python)** | 1232.819 | 0.7233 | 949.5x |
| **PyTorch Vectorized Autograd (C++/ATen)** | 1.298 | 0.8800 | 1.0x |

### PyTorch Execution Modes & Tensor Contiguity (Median of `100` Runs)

| Execution Mode (`Batch = 256`) | Median Latency (ms) | Speedup vs. Eager |
| :--- | :---: | :---: |
| **Eager Mode** | 0.13842 | 1.00x |
| **TorchScript Traced (`torch.jit.trace`)** | 0.04260 | 3.25x |
| **Compiled (`torch.compile` $\to$ `torch.jit.trace` fallback)** | 0.04494 | 3.08x |

| Tensor Memory Layout (`1024 x 1024`, `float32`) | Stride | `is_contiguous()` | Median Op Latency (ms) | Slowdown Factor |
| :--- | :---: | :---: | :---: | :---: |
| **Contiguous Tensor** | `(1024, 1)` | `True` | 0.40688 | 1.00x |
| **Non-Contiguous Transposed View** | `(1, 1024)` | `False` | 0.96937 | 2.38x |

## 4. Conclusions
1. **Topological sorting and gradient accumulation are essential for general DAGs:** Reusing a `Value` node across multiple expressions creates fan-out edges in the computation graph; traversing nodes in reverse topological order ensures downstream partial derivatives are fully summed before propagating upstream, and accumulating (`+=`) rather than overwriting prevents gradient loss at shared variables, yielding a maximum error of `5.66e-10` against PyTorch autograd.
2. **Python interpreter dispatch vs. vectorized C++ kernels:** Executing per-scalar Python object allocations and dynamic method calls took `1232.819 ms` compared to `1.298 ms` in PyTorch—a **949.5x slowdown**—because PyTorch's contiguous C++/ATen tensor kernels amortize dispatch overhead across entire batches using SIMD vectorization and BLAS GEMM routines (and Kaiming uniform weight initialization also accelerated convergence within 15 epochs, reaching `0.8800` vs. `0.7233` accuracy).
3. **When graph compilation/tracing helps and why tensor contiguity matters:** Capturing the static graph via `torch.jit.trace` reduced batch-256 inference latency by **3.25x** (`0.13842 ms` $\to$ `0.04260 ms`) by eliminating Python-to-C++ dispatch overhead across sequential `Linear` and `ReLU` layers—compilation/tracing helps most when models consist of many small operations or run at high throughput where Python interpreter overhead is non-trivial, whereas on single large matrix multiplications eager overhead is negligible; meanwhile, transposing a $1024\times1024$ tensor only swaps stride metadata (`(1024, 1)` $\to$ `(1, 1024)`), causing strided cache misses and forcing implicit deep copies during `.reshape(-1)`, slowing execution by **2.38x** (`0.40688 ms` $\to$ `0.96937 ms`).