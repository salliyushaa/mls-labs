import copy
import os
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_train_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Models: Oversized Teacher (~1.23M params) & Compact Student (~103k params)
# ---------------------------------------------------------------------------
class OversizedTeacherCNN(nn.Module):
    def __init__(self, c1: int = 32, c2: int = 64, c3: int = 128, c4: int = 128, fc_dim: int = 160):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c4 * 7 * 7, fc_dim)
        self.fc2 = nn.Linear(fc_dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = self.pool1(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = self.pool2(F.relu(self.conv4(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ---------------------------------------------------------------------------
# Measurement & Training Helpers
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_nonzero_parameters(model: nn.Module) -> int:
    return sum(int((p != 0).sum().item()) for p in model.parameters())


def get_dense_size_kb(model: nn.Module, path: str) -> float:
    m_cpu = copy.deepcopy(model).to("cpu")
    torch.save(m_cpu.state_dict(), path)
    return round(os.path.getsize(path) / 1024.0, 2)


def get_sparse_size_kb(model: nn.Module, path: str) -> float:
    sparse_dict = {}
    for name, tensor in model.state_dict().items():
        arr = tensor.detach().cpu().numpy()
        flat = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr.reshape(1, -1)
        csr = sp.csr_matrix(flat)
        sparse_dict[f"{name}_data"] = csr.data
        sparse_dict[f"{name}_indices"] = csr.indices
        sparse_dict[f"{name}_indptr"] = csr.indptr
    np.savez_compressed(path, **sparse_dict)
    return round(os.path.getsize(path) / 1024.0, 2)


def measure_latency_ms(model: nn.Module, batch_size: int = 1, n_runs: int = 100) -> float:
    """Measure dense CPU inference latency (median of n_runs after warm-up)."""
    m_cpu = copy.deepcopy(model).to("cpu").eval()
    x = torch.randn(batch_size, 1, 28, 28)
    with torch.no_grad():
        for _ in range(10):
            _ = m_cpu(x)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = m_cpu(x)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
    return float(np.median(times))


def measure_flops(model: nn.Module) -> int:
    m_copy = copy.deepcopy(model).to("cpu").eval()
    macs, _ = profile(m_copy, inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
    return int(macs * 2)


def measure_inference_energy_wh(model: nn.Module, loader: DataLoader, assumed_cpu_watts: float = 10.0) -> float:
    """Measure inference energy (Wh) across 5 full test-set passes on CPU (E = P * t)."""
    m_cpu = copy.deepcopy(model).to("cpu").eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(5):
            for imgs, _ in loader:
                _ = m_cpu(imgs)
    elapsed_hours = (time.perf_counter() - t0) / 3600.0
    return round(assumed_cpu_watts * elapsed_hours, 6)


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.to(device).eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return round(correct / total, 4)


def train_standard(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 1e-3,
    masks: dict = None,
    tag: str = "",
):
    model.to(device)
    device_masks = {k: v.to(device) for k, v in masks.items()} if masks is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            if device_masks is not None:
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if name in device_masks:
                            param.mul_(device_masks[name])
        if tag:
            print(f"  [{tag}] Epoch {ep}/{epochs} done ({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Unstructured & Structured Pruning Utilities
# ---------------------------------------------------------------------------
def apply_unstructured_pruning(base_model: nn.Module, sparsity: float, mode: str = "global"):
    model = copy.deepcopy(base_model).to("cpu")
    if sparsity == 0.0:
        return model, {}

    weight_params = [(n, p) for n, p in model.named_parameters() if "weight" in n and p.ndim >= 2]
    masks = {}

    if mode == "global":
        all_abs = torch.cat([p.detach().abs().view(-1) for _, p in weight_params])
        k = int(sparsity * all_abs.numel())
        threshold = torch.kthvalue(all_abs, k).values.item() if k > 0 else -1.0
        with torch.no_grad():
            for name, p in weight_params:
                mask = (p.abs() > threshold).float()
                p.mul_(mask)
                masks[name] = mask
    elif mode == "layerwise":
        with torch.no_grad():
            for name, p in weight_params:
                flat_abs = p.detach().abs().view(-1)
                k = int(sparsity * flat_abs.numel())
                threshold = torch.kthvalue(flat_abs, k).values.item() if k > 0 else -1.0
                mask = (p.abs() > threshold).float()
                p.mul_(mask)
                masks[name] = mask
    else:
        raise ValueError(f"Unknown pruning mode: {mode}")

    return model, masks


def build_structurally_pruned_cnn(base_model: OversizedTeacherCNN, prune_ratio: float) -> OversizedTeacherCNN:
    """Physically removes output filters with the smallest L2 norms across conv1..conv4."""
    base_cpu = copy.deepcopy(base_model).to("cpu")

    def keep_indices(conv: nn.Conv2d, ratio: float) -> torch.Tensor:
        norms = torch.norm(conv.weight.detach().view(conv.out_channels, -1), p=2, dim=1)
        n_keep = max(1, int(round(conv.out_channels * (1.0 - ratio))))
        _, idx = torch.topk(norms, k=n_keep, largest=True)
        return torch.sort(idx).values

    idx1 = keep_indices(base_cpu.conv1, prune_ratio)
    idx2 = keep_indices(base_cpu.conv2, prune_ratio)
    idx3 = keep_indices(base_cpu.conv3, prune_ratio)
    idx4 = keep_indices(base_cpu.conv4, prune_ratio)

    pruned = OversizedTeacherCNN(
        c1=len(idx1), c2=len(idx2), c3=len(idx3), c4=len(idx4), fc_dim=base_cpu.fc1.out_features
    )

    with torch.no_grad():
        pruned.conv1.weight.copy_(base_cpu.conv1.weight[idx1])
        pruned.conv1.bias.copy_(base_cpu.conv1.bias[idx1])

        pruned.conv2.weight.copy_(base_cpu.conv2.weight[idx2][:, idx1])
        pruned.conv2.bias.copy_(base_cpu.conv2.bias[idx2])

        pruned.conv3.weight.copy_(base_cpu.conv3.weight[idx3][:, idx2])
        pruned.conv3.bias.copy_(base_cpu.conv3.bias[idx3])

        pruned.conv4.weight.copy_(base_cpu.conv4.weight[idx4][:, idx3])
        pruned.conv4.bias.copy_(base_cpu.conv4.bias[idx4])

        w_fc1 = base_cpu.fc1.weight.view(base_cpu.fc1.out_features, base_cpu.conv4.out_channels, 49)
        pruned.fc1.weight.copy_(w_fc1[:, idx4, :].reshape(base_cpu.fc1.out_features, -1))
        pruned.fc1.bias.copy_(base_cpu.fc1.bias)

        pruned.fc2.weight.copy_(base_cpu.fc2.weight)
        pruned.fc2.bias.copy_(base_cpu.fc2.bias)

    return pruned


# ---------------------------------------------------------------------------
# Knowledge Distillation Training
# ---------------------------------------------------------------------------
def train_distillation(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 6,
    lr: float = 1e-3,
    T: float = 4.0,
    alpha: float = 0.5,
):
    student.to(device)
    teacher.to(device).eval()
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    ce_loss_fn = nn.CrossEntropyLoss()
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        student.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            student_logits = student(imgs)
            with torch.no_grad():
                teacher_logits = teacher(imgs)

            loss_ce = ce_loss_fn(student_logits, labels)
            loss_kl = kl_loss_fn(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
            ) * (T * T)

            loss = alpha * loss_ce + (1.0 - alpha) * loss_kl
            loss.backward()
            optimizer.step()
        print(f"  [Distilled Student] Epoch {ep}/{epochs} done ({time.perf_counter() - t0:.1f}s)", flush=True)


def main():
    set_seeds(42)
    device = get_train_device()
    print(f"Using training device: {device}", flush=True)

    results_dir = "lab07/results"
    os.makedirs(results_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # 1. Train oversized baseline CNN (~1.23M parameters)
    print("\n=== 1. Training Oversized Teacher CNN (~1.23M params) ===", flush=True)
    set_seeds(42)
    teacher = OversizedTeacherCNN()
    teacher_params = count_parameters(teacher)
    train_standard(teacher, train_loader, device=device, epochs=6, lr=1e-3, tag="Teacher")

    teacher_acc = evaluate_accuracy(teacher, test_loader, device=device)
    teacher_dense_kb = get_dense_size_kb(teacher, os.path.join(results_dir, "teacher_dense.pt"))
    teacher_sparse_kb = get_sparse_size_kb(teacher, os.path.join(results_dir, "teacher_sparse.npz"))
    teacher_lat_ms = measure_latency_ms(teacher, batch_size=1, n_runs=100)
    teacher_flops = measure_flops(teacher)
    print(f"Teacher -> Params: {teacher_params:,} | Acc: {teacher_acc:.4f} | Dense: {teacher_dense_kb} KB | Lat(B=1): {teacher_lat_ms:.4f} ms", flush=True)

    # 2. Unstructured Magnitude Pruning (Global & Layer-wise) + 3 epochs fine-tuning
    print("\n=== 2. Unstructured Magnitude Pruning (Global & Layer-wise) ===", flush=True)
    sparsities = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
    unstructured_rows = []
    model_90_global = None

    for mode in ["global", "layerwise"]:
        for sp_target in sparsities:
            if sp_target == 0.0:
                unstructured_rows.append({
                    "mode": mode,
                    "target_sparsity": 0.0,
                    "actual_sparsity": 0.0,
                    "test_accuracy": teacher_acc,
                    "dense_size_kb": teacher_dense_kb,
                    "sparse_size_kb": teacher_sparse_kb,
                    "latency_b1_ms": round(teacher_lat_ms, 4),
                })
                continue

            set_seeds(42)
            pruned_m, masks = apply_unstructured_pruning(teacher, sp_target, mode=mode)
            train_standard(pruned_m, train_loader, device=device, epochs=3, lr=5e-4, masks=masks)

            acc = evaluate_accuracy(pruned_m, test_loader, device=device)
            actual_sp = round(1.0 - (count_nonzero_parameters(pruned_m) / teacher_params), 4)
            d_kb = get_dense_size_kb(pruned_m, os.path.join(results_dir, "tmp_dense.pt"))
            s_kb = get_sparse_size_kb(pruned_m, os.path.join(results_dir, "tmp_sparse.npz"))
            lat = measure_latency_ms(pruned_m, batch_size=1, n_runs=100)

            unstructured_rows.append({
                "mode": mode,
                "target_sparsity": sp_target,
                "actual_sparsity": actual_sp,
                "test_accuracy": acc,
                "dense_size_kb": d_kb,
                "sparse_size_kb": s_kb,
                "latency_b1_ms": round(lat, 4),
            })
            print(f"[{mode:9s} | sp={sp_target:.2f}] Acc: {acc:.4f} | Dense: {d_kb:.1f} KB | Sparse: {s_kb:.1f} KB | Lat: {lat:.4f} ms", flush=True)

            if mode == "global" and sp_target == 0.9:
                model_90_global = copy.deepcopy(pruned_m).to("cpu")

    unstruct_df = pd.DataFrame(unstructured_rows)
    unstruct_df.to_csv(os.path.join(results_dir, "unstructured_pruning.csv"), index=False)

    # 3. Structured Filter Pruning (L2 norm at 10%, 25%, 50%) + 3 epochs fine-tuning
    print("\n=== 3. Structured Filter Pruning (L2 Norm) ===", flush=True)
    struct_ratios = [0.0, 0.10, 0.25, 0.50]
    struct_rows = []
    model_50_struct = None

    for r in struct_ratios:
        if r == 0.0:
            struct_rows.append({
                "filter_prune_ratio": 0.0,
                "params": teacher_params,
                "test_accuracy": teacher_acc,
                "dense_size_kb": teacher_dense_kb,
                "latency_b1_ms": round(teacher_lat_ms, 4),
                "flops": teacher_flops,
            })
            continue

        set_seeds(42)
        s_model = build_structurally_pruned_cnn(teacher, prune_ratio=r)
        train_standard(s_model, train_loader, device=device, epochs=3, lr=5e-4)

        acc = evaluate_accuracy(s_model, test_loader, device=device)
        p_count = count_parameters(s_model)
        d_kb = get_dense_size_kb(s_model, os.path.join(results_dir, "tmp_struct.pt"))
        lat = measure_latency_ms(s_model, batch_size=1, n_runs=100)
        fl = measure_flops(s_model)

        struct_rows.append({
            "filter_prune_ratio": r,
            "params": p_count,
            "test_accuracy": acc,
            "dense_size_kb": d_kb,
            "latency_b1_ms": round(lat, 4),
            "flops": fl,
        })
        print(f"[Structured | prune={int(r*100):2d}%] Params: {p_count:,} | Acc: {acc:.4f} | Size: {d_kb:.1f} KB | Lat: {lat:.4f} ms", flush=True)

        if r == 0.50:
            model_50_struct = copy.deepcopy(s_model).to("cpu")

    struct_df = pd.DataFrame(struct_rows)
    struct_df.to_csv(os.path.join(results_dir, "structured_pruning.csv"), index=False)

    # Plot Accuracy vs Sparsity for Global, Layer-wise, and Structured pruning
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for mode, label in [("global", "Global Magnitude"), ("layerwise", "Layer-wise Magnitude")]:
        sub = unstruct_df[unstruct_df["mode"] == mode]
        axes[0].plot(sub["target_sparsity"] * 100, sub["test_accuracy"] * 100, marker="o", linewidth=2, label=label)
    axes[0].set_title("Unstructured Magnitude Pruning")
    axes[0].set_xlabel("Weight Sparsity (%)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(
        struct_df["filter_prune_ratio"] * 100,
        struct_df["test_accuracy"] * 100,
        marker="s",
        color="tab:green",
        linewidth=2,
        label="Structured L2 Filter Pruning",
    )
    axes[1].set_title("Structured Filter Pruning")
    axes[1].set_xlabel("Filters Removed per Conv Layer (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.suptitle("Fashion-MNIST Accuracy vs. Pruning Sparsity (3 Fine-Tuning Epochs)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "sparsity_curves.png"), dpi=200)
    plt.close()

    # 4. Knowledge Distillation (Student ~103k params, T=4, alpha=0.5)
    print("\n=== 4. Knowledge Distillation (T=4, alpha=0.5) ===", flush=True)
    set_seeds(42)
    student_plain = StudentCNN()
    student_params = count_parameters(student_plain)
    train_standard(student_plain, train_loader, device=device, epochs=6, lr=1e-3, tag="Plain Student")
    plain_acc = evaluate_accuracy(student_plain, test_loader, device=device)
    plain_kb = get_dense_size_kb(student_plain, os.path.join(results_dir, "student_plain.pt"))
    plain_lat = measure_latency_ms(student_plain, batch_size=1, n_runs=100)
    plain_flops = measure_flops(student_plain)

    set_seeds(42)
    student_kd = StudentCNN()
    train_distillation(student_kd, teacher, train_loader, device=device, epochs=6, lr=1e-3, T=4.0, alpha=0.5)
    kd_acc = evaluate_accuracy(student_kd, test_loader, device=device)
    kd_kb = get_dense_size_kb(student_kd, os.path.join(results_dir, "student_kd.pt"))
    kd_lat = measure_latency_ms(student_kd, batch_size=1, n_runs=100)

    kd_df = pd.DataFrame([
        {
            "model": "Oversized Teacher CNN",
            "params": teacher_params,
            "test_accuracy": teacher_acc,
            "dense_size_kb": teacher_dense_kb,
            "latency_b1_ms": round(teacher_lat_ms, 4),
            "flops": teacher_flops,
        },
        {
            "model": "Student CNN (Plain CE, No Teacher)",
            "params": student_params,
            "test_accuracy": plain_acc,
            "dense_size_kb": plain_kb,
            "latency_b1_ms": round(plain_lat, 4),
            "flops": plain_flops,
        },
        {
            "model": "Student CNN (Distilled, T=4, alpha=0.5)",
            "params": student_params,
            "test_accuracy": kd_acc,
            "dense_size_kb": kd_kb,
            "latency_b1_ms": round(kd_lat, 4),
            "flops": plain_flops,
        },
    ])
    kd_df.to_csv(os.path.join(results_dir, "distillation_comparison.csv"), index=False)
    print(kd_df.to_string(index=False), flush=True)

    # 5. Ch. 9 Efficiency Pillars Summary Table (Data, Model, Compute, Energy)
    print("\n=== 5. Measuring Energy & Building Ch. 9 Efficiency Summary ===", flush=True)
    e_teacher = measure_inference_energy_wh(teacher, test_loader)
    e_pruned_unstruct = measure_inference_energy_wh(model_90_global, test_loader)
    e_pruned_struct = measure_inference_energy_wh(model_50_struct, test_loader)
    e_student_kd = measure_inference_energy_wh(student_kd, test_loader)

    row_90 = unstruct_df[(unstruct_df["mode"] == "global") & (unstruct_df["target_sparsity"] == 0.9)].iloc[0]
    row_50s = struct_df[struct_df["filter_prune_ratio"] == 0.50].iloc[0]

    pillars_df = pd.DataFrame([
        {
            "variant": "Baseline Teacher CNN",
            "data_pillar": "Fashion-MNIST 28x28 (1ch)",
            "model_params_and_size": f"{teacher_params:,} params | {teacher_dense_kb} KB",
            "compute_flops_and_lat": f"{teacher_flops:,} FLOPs | {teacher_lat_ms:.4f} ms",
            "energy_5x_test_wh": e_teacher,
            "test_accuracy": teacher_acc,
        },
        {
            "variant": "Unstructured Pruned (90% Global)",
            "data_pillar": "Fashion-MNIST 28x28 (1ch)",
            "model_params_and_size": f"{int(teacher_params*0.1):,} nz | {row_90['sparse_size_kb']} KB (sparse)",
            "compute_flops_and_lat": f"{teacher_flops:,} dense FLOPs | {row_90['latency_b1_ms']:.4f} ms",
            "energy_5x_test_wh": e_pruned_unstruct,
            "test_accuracy": row_90["test_accuracy"],
        },
        {
            "variant": "Structured Pruned (50% Filters)",
            "data_pillar": "Fashion-MNIST 28x28 (1ch)",
            "model_params_and_size": f"{int(row_50s['params']):,} params | {row_50s['dense_size_kb']} KB",
            "compute_flops_and_lat": f"{int(row_50s['flops']):,} FLOPs | {row_50s['latency_b1_ms']:.4f} ms",
            "energy_5x_test_wh": e_pruned_struct,
            "test_accuracy": row_50s["test_accuracy"],
        },
        {
            "variant": "Distilled Student CNN (~103k)",
            "data_pillar": "Fashion-MNIST + Soft Logits (T=4)",
            "model_params_and_size": f"{student_params:,} params | {kd_kb} KB",
            "compute_flops_and_lat": f"{plain_flops:,} FLOPs | {kd_lat:.4f} ms",
            "energy_5x_test_wh": e_student_kd,
            "test_accuracy": kd_acc,
        },
    ])
    pillars_df.to_csv(os.path.join(results_dir, "efficiency_pillars.csv"), index=False)
    print(pillars_df.to_string(index=False), flush=True)

    for tmp in ["tmp_dense.pt", "tmp_sparse.npz", "tmp_struct.pt"]:
        p = os.path.join(results_dir, tmp)
        if os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    main()