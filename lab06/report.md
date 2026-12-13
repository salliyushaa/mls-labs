# Lab 6: Training Pipelines and Experiment Tracking

## 1. Goal
Build a reproducible, config-driven PyTorch training pipeline with deterministic seeding, MLflow experiment tracking, checkpointing and resume support, DataLoader throughput benchmarking, optimizer/scheduler comparison, and gradient accumulation verification, alongside an individual project proposal (`proposal.md`).

## 2. Method
- **Configuration & Reproducibility:** Parameterized dataset, model (`Lab3CNN` on `CIFAR-10`, `50,000` train / `10,000` validation images), optimizer, scheduler, and system settings in `config.yaml` with fixed random seed `42` (`random`, `numpy`, `torch`, `cudnn.deterministic=True`).
- **Experiment Tracking & Checkpointing:** Logged hyperparameters, configuration artifacts, per-epoch metrics (`train_loss`, `train_acc`, `val_acc`, `throughput_samples_sec`, `lr`), and model/optimizer/scheduler checkpoints (`results/checkpoints/last.pt`) via `MLflow` (`results/mlruns`).
- **DataLoader & Batch Scaling Benchmarks:** Measured training throughput (`images/sec`) across `num_workers` $\in \{0, 1, 2, 4, 8\}$ and batch sizes $\{32, 64, 128, 256, 512\}$ on Apple Silicon (`mps`).
- **Optimizers, Schedulers & Gradient Accumulation:** Compared `Adam (lr=0.001)` with `CosineAnnealingLR`, `StepLR (step=3, gamma=0.1)`, and `ReduceLROnPlateau` against `SGD+Momentum (lr=0.01, momentum=0.9)` over `5` epochs, and verified numerical equivalence between `batch_size=256, grad_accum_steps=1` and `batch_size=64, grad_accum_steps=4`.

## 3. Results

### DataLoader `num_workers` Throughput Scaling (`Batch Size = 64`, `CIFAR-10` on Apple Silicon `mps`)

| `num_workers` | Median Throughput (img/s) | Val Accuracy (Epoch 2) | Notes |
| :---: | :---: | :---: | :--- |
| **0** | `4,699.0` | `0.6641` | Fastest on macOS (`spawn` IPC overhead avoided) |
| **1** | `3,588.3` | `0.6641` | Subprocess serialization overhead reduces throughput by 23.6% |
| **2** | `2,432.2` | `0.6641` | Increased macOS `spawn` worker contention |
| **4** | `1,414.2` | `0.6641` | 3.3x slower than single-process loading for in-memory CIFAR-10 |
| **8** | `775.5` | `0.6641` | Severe IPC bottleneck (6.1x slower than `num_workers=0`) |

![DataLoader Workers Throughput](results/workers_plot.png)

### Batch Size Scaling (`num_workers = 4`, `5` Epochs, `Adam + CosineAnnealingLR`)

| Batch Size | Final Train Loss | Final Val Accuracy | Median Throughput (img/s) |
| :---: | :---: | :---: | :---: |
| **32** | `0.5382` | `0.7296` | `1,248.7` |
| **64** | `0.6063` | `0.7232` | `1,443.3` |
| **128** | `0.7234` | `0.7017` | `1,486.2` |
| **256** | `0.8492` | `0.6765` | `1,559.3` |

### Optimizer & Learning Rate Scheduler Comparison (`Batch Size = 64`, `num_workers = 0`, `5` Epochs)

| Optimizer & Scheduler | Initial LR | Final LR | Final Train Loss | Final Val Accuracy | Median Throughput (img/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Adam` + `StepLR` (`step=3, gamma=0.1`)** | `0.001` | `0.0001` | `0.6094` | `0.7246` | `4,572.9` |
| **`SGD (momentum=0.9)` + `CosineAnnealingLR`** | `0.010` | `0.0050` | `0.6030` | `0.7237` | `4,514.7` |
| **`Adam` + `CosineAnnealingLR`** | `0.001` | `0.0005` | `0.5960` | `0.7224` | `4,591.1` |
| **`Adam` + `ReduceLROnPlateau`** | `0.001` | `0.0010` | `0.6158` | `0.7224` | `4,553.3` |

### Gradient Accumulation Verification (`Effective Batch Size = 256`, `5` Epochs)

| Configuration | Effective Batch | Final Train Loss | Final Val Accuracy | Median Throughput (img/s) |
| :--- | :---: | :---: | :---: | :---: |
| **`batch_size=256`, `grad_accum_steps=1`** | `256` | `0.8492` | `0.6765` | `8,054.8` |
| **`batch_size=64`, `grad_accum_steps=4`** | `256` | `0.8532` | `0.6773` | `4,544.7` |

- **Checkpoint Resume Verification:** Resumed training from `results/checkpoints/last.pt` (epoch 3 $\to$ 5), reproducing exact loss (`0.6065`) and validation accuracy (`0.7232`) continuity.
- **Project Proposal:** Documented in `proposal.md` (*Lightweight Real-Time Plant Disease Classification for Edge Devices*).

## 4. Conclusions
1. **Single-process data loading (`num_workers=0`) is optimal on macOS for small in-memory datasets:** Because macOS uses `spawn` rather than `fork` to create worker processes, spawning `4`–`8` workers introduced heavy IPC and tensor serialization overhead, dropping throughput from `4,699.0 img/s` (`num_workers=0`) down to `775.5 img/s` (`num_workers=8`) while producing bit-identical validation accuracy (`0.6641`).
2. **Gradient accumulation matches large-batch optimization dynamics:** Accumulating gradients over `4` micro-batches of size `64` achieved virtually identical convergence (`0.6773` val accuracy, `0.8532` train loss) to a native batch size of `256` (`0.6765` val accuracy, `0.8492` train loss), enabling large effective batch sizes under tight memory budgets at the cost of lower per-step hardware utilization (`4,544.7` vs. `8,054.8 img/s`).
3. **Configuration-driven pipelines and MLflow tracking eliminate experimental drift:** Decoupling hyperparameters into `config.yaml` and persisting full training states (`model`, `optimizer`, `scheduler`) alongside MLflow artifacts ensured seamless checkpoint resumption and direct apples-to-apples comparison across schedulers and optimizers.