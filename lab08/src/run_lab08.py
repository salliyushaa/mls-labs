import copy
import os
import platform
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.ao.quantization as tq
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_quant_backend() -> str:
    arch = platform.machine().lower()
    if "arm" in arch or "aarch64" in arch:
        return "qnnpack"
    return "fbgemm"


# ---------------------------------------------------------------------------
# Quantizable CNN Architectures (Teacher / Baseline & Compact Student)
# ---------------------------------------------------------------------------
class QuantizableBaselineCNN(nn.Module):
    def __init__(self, c1: int = 32, c2: int = 64, c3: int = 128, fc_dim: int = 160):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = nn.Sequential(nn.Conv2d(1, c1, kernel_size=3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Sequential(nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Sequential(nn.Conv2d(c2, c3, kernel_size=3, padding=1), nn.ReLU())
        self.fc1 = nn.Sequential(nn.Linear(c3 * 7 * 7, fc_dim), nn.ReLU())
        self.fc2 = nn.Linear(fc_dim, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.conv3(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_model(self):
        tq.fuse_modules(self.conv1, ["0", "1"], inplace=True)
        tq.fuse_modules(self.conv2, ["0", "1"], inplace=True)
        tq.fuse_modules(self.conv3, ["0", "1"], inplace=True)
        tq.fuse_modules(self.fc1, ["0", "1"], inplace=True)


class QuantizableStudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = nn.Sequential(nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Sequential(nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Sequential(nn.Linear(32 * 7 * 7, 64), nn.ReLU())
        self.fc2 = nn.Linear(64, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_model(self):
        tq.fuse_modules(self.conv1, ["0", "1"], inplace=True)
        tq.fuse_modules(self.conv2, ["0", "1"], inplace=True)
        tq.fuse_modules(self.fc1, ["0", "1"], inplace=True)


# ---------------------------------------------------------------------------
# 1. Manual Symmetric Quantization (8-bit, 4-bit, 2-bit; Per-Tensor vs Per-Channel)
# ---------------------------------------------------------------------------
def manual_symmetric_quantize(w: torch.Tensor, num_bits: int, per_channel: bool = False) -> tuple:
    qmax = (2 ** (num_bits - 1)) - 1  # 127 for 8-bit, 7 for 4-bit, 1 for 2-bit
    qmin = -qmax

    if not per_channel:
        max_abs = float(w.abs().max().item())
        scale = max(max_abs / qmax, 1e-12)
        w_q = torch.clamp(torch.round(w / scale), qmin, qmax)
        w_deq = w_q * scale
    else:
        # Channel axis = 0 (output channels / output neurons)
        flat = w.view(w.shape[0], -1)
        max_abs = flat.abs().max(dim=1).values
        scales = torch.clamp(max_abs / qmax, min=1e-12)
        view_shape = [w.shape[0]] + [1] * (w.ndim - 1)
        scales_b = scales.view(*view_shape)
        w_q = torch.clamp(torch.round(w / scales_b), qmin, qmax)
        w_deq = w_q * scales_b

    mse = float(F.mse_loss(w_deq, w).item())
    return w_q, w_deq, mse


def run_manual_quantization_experiment(weight_tensor: torch.Tensor, results_dir: str) -> pd.DataFrame:
    rows = []
    for bits in [8, 4, 2]:
        _, _, mse_tensor = manual_symmetric_quantize(weight_tensor, num_bits=bits, per_channel=False)
        _, _, mse_channel = manual_symmetric_quantize(weight_tensor, num_bits=bits, per_channel=True)
        ratio = round(mse_tensor / max(mse_channel, 1e-18), 2)
        rows.append({
            "bit_width": f"{bits}-bit (qmax={(2**(bits-1))-1})",
            "per_tensor_mse": f"{mse_tensor:.6e}",
            "per_channel_mse": f"{mse_channel:.6e}",
            "per_tensor_to_channel_error_ratio": f"{ratio}x",
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "manual_quantization_mse.csv"), index=False)
    print("\n=== 1. Manual Symmetric Quantization MSE (Per-Tensor vs. Per-Channel) ===", flush=True)
    print(df.to_string(index=False), flush=True)
    return df


# ---------------------------------------------------------------------------
# Helpers: Training, Evaluation, Latency, Size
# ---------------------------------------------------------------------------
def train_model(model: nn.Module, train_loader: DataLoader, epochs: int = 5, lr: float = 1e-3, masks: dict = None):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    dev_masks = {k: v.to(device) for k, v in masks.items()} if masks else None
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            if dev_masks:
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if name in dev_masks:
                            p.mul_(dev_masks[name])
    model.to("cpu").eval()


def train_distilled_student(student: nn.Module, teacher: nn.Module, train_loader: DataLoader, epochs: int = 5, T: float = 4.0, alpha: float = 0.5):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    student.to(device)
    teacher.to(device).eval()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    kl_fn = nn.KLDivLoss(reduction="batchmean")

    for _ in range(epochs):
        student.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            s_logits = student(imgs)
            with torch.no_grad():
                t_logits = teacher(imgs)
            loss_ce = ce_fn(s_logits, labels)
            loss_kl = kl_fn(F.log_softmax(s_logits / T, dim=1), F.softmax(t_logits / T, dim=1)) * (T * T)
            loss = alpha * loss_ce + (1.0 - alpha) * loss_kl
            loss.backward()
            optimizer.step()
    student.to("cpu").eval()
    teacher.to("cpu").eval()


def apply_global_pruning(base_model: nn.Module, sparsity: float = 0.75):
    model = copy.deepcopy(base_model).to("cpu")
    weight_params = [(n, p) for n, p in model.named_parameters() if "weight" in n and p.ndim >= 2]
    all_abs = torch.cat([p.detach().abs().view(-1) for _, p in weight_params])
    k = int(sparsity * all_abs.numel())
    threshold = torch.kthvalue(all_abs, k).values.item()
    masks = {}
    with torch.no_grad():
        for name, p in weight_params:
            mask = (p.abs() > threshold).float()
            p.mul_(mask)
            masks[name] = mask
    return model, masks


def evaluate_cpu_accuracy(model: nn.Module, test_loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return round(correct / total, 4)


def get_model_size_kb(model: nn.Module, path: str) -> float:
    torch.save(model.state_dict(), path)
    sz = round(os.path.getsize(path) / 1024.0, 2)
    os.remove(path)
    return sz


def measure_cpu_latency_ms(model: nn.Module, batch_size: int = 1, n_runs: int = 100) -> float:
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
    return float(np.median(times))


def apply_static_quantization(fp32_model: nn.Module, calib_loader: DataLoader, backend: str) -> nn.Module:
    torch.backends.quantized.engine = backend
    q_model = copy.deepcopy(fp32_model).to("cpu").eval()
    q_model.fuse_model()
    q_model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(q_model, inplace=True)

    # Calibrate on 500 random training images
    with torch.no_grad():
        for imgs, _ in calib_loader:
            _ = q_model(imgs)

    tq.convert(q_model, inplace=True)
    return q_model


def main():
    set_seeds(42)
    results_dir = "lab08/results"
    os.makedirs(results_dir, exist_ok=True)

    backend = get_quant_backend()
    torch.backends.quantized.engine = backend
    print(f"Platform: {platform.machine()} | Quantization Backend: {backend}", flush=True)

    # Dataset: Fashion-MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # 500 random training images for static quantization calibration
    rng = np.random.default_rng(42)
    calib_indices = rng.choice(len(train_ds), size=500, replace=False).tolist()
    calib_loader = DataLoader(Subset(train_ds, calib_indices), batch_size=64, shuffle=False)

    # Train FP32 Baseline CNN (~1.10M params)
    print("\nTraining FP32 Baseline CNN...", flush=True)
    set_seeds(42)
    baseline_fp32 = QuantizableBaselineCNN()
    train_model(baseline_fp32, train_loader, epochs=5, lr=1e-3)

    # 1. Manual Weight Tensor Quantization (using fc1 weight tensor)
    sample_weights = baseline_fp32.fc1[0].weight.detach().clone()
    run_manual_quantization_experiment(sample_weights, results_dir)

    # 2. Post-Training Dynamic Quantization (quantizes nn.Linear layers)
    print("\n=== 2. Post-Training Dynamic Quantization ===", flush=True)
    dynamic_quant_model = tq.quantize_dynamic(
        copy.deepcopy(baseline_fp32), {nn.Linear}, dtype=torch.qint8
    )

    # 3. Post-Training Static Quantization (calibrated on 500 random training images)
    print("=== 3. Post-Training Static Quantization (500-image calibration) ===", flush=True)
    static_quant_model = apply_static_quantization(baseline_fp32, calib_loader, backend=backend)

    # 4. ONNX Export & ONNX Runtime Verification
    print("\n=== 4. ONNX Export & ONNX Runtime Verification ===", flush=True)
    onnx_path = os.path.join(results_dir, "baseline_cnn.onnx")
    dummy_in = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        baseline_fp32,
        dummy_in,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    test_sample = torch.randn(16, 1, 28, 28)
    with torch.no_grad():
        pt_out = baseline_fp32(test_sample).numpy()
    ort_out = ort_session.run(None, {"input": test_sample.numpy()})[0]
    max_onnx_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"ONNX Numerical Verification -> Max abs diff vs PyTorch: {max_onnx_diff:.2e} (threshold < 1e-4)", flush=True)
    assert max_onnx_diff < 1e-4, f"ONNX diff too high: {max_onnx_diff}"

    # Benchmark ONNX Runtime latency (Batch 1, median of 100 runs)
    ort_in_b1 = {"input": np.random.randn(1, 1, 28, 28).astype(np.float32)}
    for _ in range(10):
        _ = ort_session.run(None, ort_in_b1)
    ort_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = ort_session.run(None, ort_in_b1)
        t1 = time.perf_counter()
        ort_times.append((t1 - t0) * 1000.0)
    ort_lat_ms = float(np.median(ort_times))
    onnx_size_kb = round(os.path.getsize(onnx_path) / 1024.0, 2)
    print(f"ONNX Runtime (CPU) -> Size: {onnx_size_kb} KB | Median Latency B=1: {ort_lat_ms:.4f} ms", flush=True)

    # 5. Build Pruned, Distilled, Pruned+Quant, Distilled+Quant Variants
    print("\n=== 5. Evaluating All 7 Deployment Variants ===", flush=True)
    set_seeds(42)
    pruned_fp32, p_masks = apply_global_pruning(baseline_fp32, sparsity=0.75)
    train_model(pruned_fp32, train_loader, epochs=2, lr=5e-4, masks=p_masks)
    pruned_static_quant = apply_static_quantization(pruned_fp32, calib_loader, backend=backend)

    set_seeds(42)
    distilled_fp32 = QuantizableStudentCNN()
    train_distilled_student(distilled_fp32, baseline_fp32, train_loader, epochs=5, T=4.0, alpha=0.5)
    distilled_static_quant = apply_static_quantization(distilled_fp32, calib_loader, backend=backend)

    variants = [
        ("1. Baseline (FP32)", baseline_fp32),
        ("2. Pruned (75% Global FP32)", pruned_fp32),
        ("3. Distilled Student (FP32)", distilled_fp32),
        (f"4. Dynamic Quant (INT8 Linear, {backend})", dynamic_quant_model),
        (f"5. Static Quant (INT8 Full, {backend})", static_quant_model),
        (f"6. Pruned + Static Quant (INT8, {backend})", pruned_static_quant),
        (f"7. Distilled + Static Quant (INT8, {backend})", distilled_static_quant),
    ]

    rows = []
    for label, mod in variants:
        acc = evaluate_cpu_accuracy(mod, test_loader)
        sz_kb = get_model_size_kb(mod, os.path.join(results_dir, "tmp_var.pt"))
        lat_ms = measure_cpu_latency_ms(mod, batch_size=1, n_runs=100)
        rows.append({
            "variant": label,
            "test_accuracy": acc,
            "size_kb": sz_kb,
            "latency_b1_ms": round(lat_ms, 4),
        })

    # Also log ONNX Runtime row separately in CSV
    rows.append({
        "variant": "8. Baseline ONNX Runtime (FP32 CPU)",
        "test_accuracy": rows[0]["test_accuracy"],
        "size_kb": onnx_size_kb,
        "latency_b1_ms": round(ort_lat_ms, 4),
    })

    df_variants = pd.DataFrame(rows)
    df_variants.to_csv(os.path.join(results_dir, "variants_comparison.csv"), index=False)
    print(df_variants.to_string(index=False), flush=True)

    # Plot Accuracy vs Latency and Accuracy vs Size (for the 7 core variants)
    core_df = df_variants.iloc[:7]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax1 = axes[0]
    for _, r in core_df.iterrows():
        ax1.scatter(r["latency_b1_ms"], r["test_accuracy"] * 100.0, s=110)
        short_name = r["variant"].split("(")[0].strip()
        ax1.annotate(short_name, (r["latency_b1_ms"], r["test_accuracy"] * 100.0),
                     textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax1.set_title("Test Accuracy vs. Batch-1 CPU Latency")
    ax1.set_xlabel("Median Inference Latency (ms)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.margins(0.2)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = axes[1]
    for _, r in core_df.iterrows():
        ax2.scatter(r["size_kb"], r["test_accuracy"] * 100.0, s=110)
        short_name = r["variant"].split("(")[0].strip()
        ax2.annotate(short_name, (r["size_kb"], r["test_accuracy"] * 100.0),
                     textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax2.set_title("Test Accuracy vs. Model Size")
    ax2.set_xlabel("Serialized Model Size (KB)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.margins(0.2)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(f"Pruning, Distillation & Quantization Trade-offs (Backend: {backend})")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "quantization_tradeoffs.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    main()