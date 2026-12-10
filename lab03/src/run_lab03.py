import copy
import os
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from thop import profile
from torch.utils.data import DataLoader, random_split
from torchinfo import summary
from torchvision import datasets, transforms


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    # Keep CPU deterministic & clean for FLOPs/latency comparison, or use MPS/CUDA if desired.
    # Using CPU ensures identical behavior across torchinfo, thop, and latency profiling.
    return torch.device("cpu")


class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class AttentionModel(nn.Module):
    def __init__(self, patch_size: int = 7, d_model: int = 64, nhead: int = 4, dim_feedforward: int = 128):
        super().__init__()
        self.patch_size = patch_size
        patch_dim = 1 * patch_size * patch_size  # 49
        self.patch_proj = nn.Linear(patch_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(d_model, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 28, 28) -> split into 16 patches of 7x7 -> (B, 16, 49)
        B, C, H, W = x.shape
        p = self.patch_size
        patches = x.unfold(2, p, p).unfold(3, p, p)  # (B, 1, 4, 4, 7, 7)
        patches = patches.contiguous().view(B, -1, C * p * p)  # (B, 16, 49)
        tokens = self.patch_proj(patches)  # (B, 16, 64)
        encoded = self.encoder(tokens)     # (B, 16, 64)
        pooled = encoded.mean(dim=1)       # (B, 64)
        return self.head(pooled)           # (B, 10)


def compute_hand_flops() -> dict:
    """
    Hand-calculated representative layer FLOPs (1 MAC = 2 FLOPs) using Ch. 4 formulas:
    1) MLP Linear(784, 256): 2 * in * out
    2) CNN Conv2d(16, 32, K=3) on 14x14 input -> 14x14 output: 2 * K * K * C_in * C_out * H_out * W_out
    3) Attention Single Transformer Layer (seq=16, d_model=64, d_ff=128):
       - QKV projections: 2 * seq * d_model * (3 * d_model)
       - Attention scores (Q @ K^T): 2 * seq^2 * d_model
       - Attention weighted sum (Attn @ V): 2 * seq^2 * d_model
       - Out projection: 2 * seq * d_model * d_model
       - FFN (2 linear layers: d_model->d_ff and d_ff->d_model): 2 * (2 * seq * d_model * d_ff)
    """
    mlp_layer1_flops = 2 * 784 * 256
    cnn_conv2_flops = 2 * 3 * 3 * 16 * 32 * 14 * 14

    seq, d_model, d_ff = 16, 64, 128
    qkv_flops = 2 * seq * d_model * (3 * d_model)
    attn_scores_flops = 2 * (seq ** 2) * d_model
    attn_value_flops = 2 * (seq ** 2) * d_model
    out_proj_flops = 2 * seq * d_model * d_model
    ffn_flops = 2 * (2 * seq * d_model * d_ff)
    attn_block_flops = qkv_flops + attn_scores_flops + attn_value_flops + out_proj_flops + ffn_flops

    return {
        "MLP (Linear 784->256)": mlp_layer1_flops,
        "CNN (Conv2d 16->32, 3x3, 14x14)": cnn_conv2_flops,
        "Attention (1 Encoder Layer, seq=16, d=64)": attn_block_flops,
    }


def measure_latency(model: nn.Module, batch_size: int, n_runs: int, device: torch.device) -> float:
    model.eval()
    dummy_input = torch.randn(batch_size, 1, 28, 28, device=device)

    with torch.no_grad():
        # Warm-up
        for _ in range(5):
            _ = model(dummy_input)

        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    return float(np.median(times_ms))


def train_and_evaluate(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\n--- Training {name} for {epochs} epochs ---")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            total_train += images.size(0)

        train_loss = running_loss / total_train

        # Validation accuracy
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Test evaluation
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

    test_acc = round(test_correct / test_total, 4)
    print(f"{name} Final Test Accuracy: {test_acc:.4f}")
    return test_acc


def main():
    set_seeds(42)
    device = get_device()
    results_dir = "lab03/results"
    os.makedirs(results_dir, exist_ok=True)

    # 1. Dataset: Fashion-MNIST (55k train / 5k val / 10k test)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    full_train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(full_train_ds, [55000, 5000], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    # 2. Define models & 3. Compute cost (torchinfo + thop + latency)
    models_dict = {
        "MLP": MLPModel(),
        "CNN": CNNModel(),
        "Attention": AttentionModel(),
    }

    hand_flops = compute_hand_flops()
    print("=== Representative Layer Hand-Calculated FLOPs (Ch. 4) ===")
    for k, v in hand_flops.items():
        print(f"{k}: {v:,} FLOPs")

    records = []
    for name, model in models_dict.items():
        # Parameter count via torchinfo
        info = summary(model, input_size=(1, 1, 28, 28), verbose=0)
        total_params = info.total_params

        # Full model MACs & FLOPs via thop
        model_copy = copy.deepcopy(model).eval()
        dummy_input = torch.randn(1, 1, 28, 28)
        macs, thop_params = profile(model_copy, inputs=(dummy_input,), verbose=False)
        thop_flops = int(macs * 2)  # 1 MAC = 2 FLOPs

        # Latency benchmarks: batch 1 (100 runs) and batch 128 (20 runs)
        lat_b1_ms = measure_latency(model, batch_size=1, n_runs=100, device=device)
        lat_b128_ms = measure_latency(model, batch_size=128, n_runs=20, device=device)

        # 4. Train for 5 epochs with Adam lr=1e-3, batch 128
        set_seeds(42)
        test_acc = train_and_evaluate(
            name, model, train_loader, val_loader, test_loader, device=device, epochs=5, lr=1e-3
        )

        records.append({
            "architecture": name,
            "params_torchinfo": int(total_params),
            "thop_macs": int(macs),
            "thop_flops_2x_macs": thop_flops,
            "latency_b1_median_ms": round(lat_b1_ms, 4),
            "latency_b128_median_ms": round(lat_b128_ms, 4),
            "test_accuracy": test_acc,
        })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(results_dir, "architecture_costs.csv"), index=False)
    print("\n=== Summary Table ===")
    print(df.to_string(index=False))

    # 5. Plot accuracy vs parameters and accuracy vs latency
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Test Accuracy vs Parameters
    ax1 = axes[0]
    for _, row in df.iterrows():
        ax1.scatter(row["params_torchinfo"] / 1000.0, row["test_accuracy"] * 100.0, s=140)
        ax1.annotate(
            f"{row['architecture']}\n({row['params_torchinfo']/1000:.1f}k, {row['test_accuracy']*100:.2f}%)",
            (row["params_torchinfo"] / 1000.0, row["test_accuracy"] * 100.0),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )
    ax1.set_title("Test Accuracy vs. Parameter Count")
    ax1.set_xlabel("Parameters (Thousands)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.margins(0.25)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Plot 2: Test Accuracy vs Batch-128 Latency
    ax2 = axes[1]
    for _, row in df.iterrows():
        ax2.scatter(row["latency_b128_median_ms"], row["test_accuracy"] * 100.0, s=140)
        ax2.annotate(
            f"{row['architecture']}\n({row['latency_b128_median_ms']:.2f} ms, {row['test_accuracy']*100:.2f}%)",
            (row["latency_b128_median_ms"], row["test_accuracy"] * 100.0),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )
    ax2.set_title("Test Accuracy vs. Batch-128 Inference Latency")
    ax2.set_xlabel("Median Batch-128 Latency (ms)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.margins(0.25)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Fashion-MNIST Architecture Trade-offs (5 Epochs, Adam lr=1e-3)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "tradeoff_plots.png"), dpi=200)
    plt.close()
    print(f"Saved plots to {results_dir}/tradeoff_plots.png")


if __name__ == "__main__":
    main()