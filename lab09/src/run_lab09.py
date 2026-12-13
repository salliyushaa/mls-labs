import json
import os
import platform
import random
import subprocess
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from codecarbon import EmissionsTracker
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

warnings.filterwarnings("ignore")

SEED = 42
WARMUP = 10
REPS = 100
RESULTS_DIR = "lab09/results"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FashionMNISTCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_cpu_info():
    cpu_count = os.cpu_count() or 4
    brand = platform.processor() or "Unknown CPU"
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                brand = out
        except Exception:
            pass
    return brand, cpu_count


def train_and_export_model(device: torch.device):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_ds = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
    # Используем подвыборку 12,000 изображений на 2 эпохи для быстрого, но полноценного обучения
    sub_ds = Subset(train_ds, range(12000))
    train_loader = DataLoader(sub_ds, batch_size=64, shuffle=True, num_workers=0)

    model = FashionMNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Task 6 (часть 1): Оценка энергии и углеродного следа обучения с CodeCarbon
    tracker = EmissionsTracker(
        project_name="lab09_training",
        output_dir=RESULTS_DIR,
        output_file="emissions_train.csv",
        log_level="error",
        save_to_file=True,
    )
    tracker.start()
    t0 = time.perf_counter()
    model.train()
    for _epoch in range(2):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(inputs if False else model(inputs), labels)
            loss.backward()
            optimizer.step()
    train_duration = time.perf_counter() - t0
    train_emissions_kg = tracker.stop() or 0.0
    train_energy_kwh = getattr(tracker.final_emissions_data, "energy_consumed", 0.0)

    model.eval()
    onnx_path = os.path.join(RESULTS_DIR, "fashion_mnist_cnn.onnx")
    dummy_input = torch.randn(1, 1, 28, 28, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )

    train_carbon = {
        "stage": "Training (2 epochs, 12,000 samples, bs=64)",
        "duration_sec": round(train_duration, 4),
        "energy_kwh": float(train_energy_kwh),
        "emissions_kg_co2eq": float(train_emissions_kg),
    }
    return model, onnx_path, train_carbon


def task2_single_sample_latency(model: nn.Module):
    print("\n=== Task 2: Single-Sample Latency & Cold-Start Analysis ===")
    model.eval()
    x = torch.randn(1, 1, 28, 28)

    warmup_latencies = []
    measured_latencies = []

    with torch.no_grad():
        for _ in range(WARMUP):
            t0 = time.perf_counter()
            _ = model(x)
            warmup_latencies.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(REPS):
            t0 = time.perf_counter()
            _ = model(x)
            measured_latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(measured_latencies)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    first_cold_ms = float(warmup_latencies[0])
    warmup_mean_ms = float(np.mean(warmup_latencies))

    print(f"First cold-start iter: {first_cold_ms:.4f} ms | Warmup mean: {warmup_mean_ms:.4f} ms")
    print(f"Measured (n={REPS}): p50={p50:.4f} ms | p95={p95:.4f} ms | p99={p99:.4f} ms | mean={mean_ms:.4f}±{std_ms:.4f} ms")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(arr, bins=20, color="#2b5c8f", edgecolor="white", alpha=0.9)
    axes[0].axvline(p50, color="#2ca02c", linestyle="--", linewidth=1.8, label=f"p50 = {p50:.3f} ms")
    axes[0].axvline(p95, color="#ff7f0e", linestyle="--", linewidth=1.8, label=f"p95 = {p95:.3f} ms")
    axes[0].axvline(p99, color="#d62728", linestyle="--", linewidth=1.8, label=f"p99 = {p99:.3f} ms")
    axes[0].set_title("Single-Sample Latency Distribution (100 Measured Runs)")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    all_iters = warmup_latencies + measured_latencies
    axes[1].plot(range(1, len(all_iters) + 1), all_iters, marker="o", markersize=3, linewidth=1.2, color="#1f77b4")
    axes[1].axvspan(1, WARMUP, color="#ff9896", alpha=0.35, label="Warm-up / Cold-start (1..10)")
    axes[1].set_title("Iteration-by-Iteration Latency (Cold-Start vs. Steady State)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "latency_histogram.png"), dpi=160)
    plt.close()

    return {
        "first_cold_ms": round(first_cold_ms, 4),
        "warmup_mean_ms": round(warmup_mean_ms, 4),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "throughput_img_s": round(1000.0 / p50, 1),
    }


def task3_batch_throughput(model: nn.Module):
    print("\n=== Task 3: Throughput vs. Batch Size ===")
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    rows = []
    model.eval()

    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.randn(bs, 1, 28, 28)
            for _ in range(WARMUP):
                _ = model(x)
            lats = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                _ = model(x)
                lats.append(time.perf_counter() - t0)
            p50_s = float(np.percentile(lats, 50))
            p95_ms = float(np.percentile(lats, 95)) * 1000.0
            throughput = bs / p50_s
            rows.append({
                "batch_size": bs,
                "p50_latency_ms": round(p50_s * 1000.0, 4),
                "p95_latency_ms": round(p95_ms, 4),
                "throughput_img_s": round(throughput, 1),
            })
            print(f"Batch {bs:3d} | p50: {p50_s * 1000.0:7.3f} ms | Throughput: {throughput:10.1f} img/s")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "batch_scaling.csv"), index=False)

    plt.figure(figsize=(8, 4.5))
    plt.plot(df["batch_size"], df["throughput_img_s"], marker="o", linewidth=2, color="#2b5c8f")
    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, [str(b) for b in batch_sizes])
    plt.title("Inference Throughput vs. Batch Size (Fashion-MNIST CNN)")
    plt.xlabel("Batch Size (log2 scale)")
    plt.ylabel("Throughput (images / sec)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "batch_throughput.png"), dpi=160)
    plt.close()

    return rows


def task4_cpu_thread_scaling(model: nn.Module, max_threads: int):
    print("\n=== Task 4: CPU Thread Scaling ===")
    candidates = [1, 2, 4, 8, max_threads]
    thread_counts = sorted(list({t for t in candidates if t <= max_threads}))
    # Используем batch_size=32, чтобы нагрузка была достаточно крупной для многопоточного параллелизма
    x = torch.randn(32, 1, 28, 28)
    model.eval()

    rows = []
    base_time = None

    with torch.no_grad():
        for nt in thread_counts:
            torch.set_num_threads(nt)
            for _ in range(WARMUP):
                _ = model(x)
            lats = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                _ = model(x)
                lats.append(time.perf_counter() - t0)
            p50_ms = float(np.percentile(lats, 50)) * 1000.0
            if base_time is None:
                base_time = p50_ms
            speedup = base_time / p50_ms
            efficiency = (speedup / nt) * 100.0
            rows.append({
                "threads": nt,
                "p50_latency_ms": round(p50_ms, 4),
                "measured_speedup": round(speedup, 3),
                "ideal_linear_speedup": nt,
                "parallel_efficiency_pct": round(efficiency, 1),
            })
            print(f"Threads: {nt:2d} | p50: {p50_ms:7.3f} ms | Speedup: {speedup:.2f}x (Ideal: {nt}x)")

    # Возвращаем оптимальное число потоков по умолчанию
    torch.set_num_threads(min(4, max_threads))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "thread_scaling.csv"), index=False)

    plt.figure(figsize=(8, 4.5))
    plt.plot(df["threads"], df["measured_speedup"], marker="o", linewidth=2, label="Measured Speedup", color="#2b5c8f")
    plt.plot(df["threads"], df["ideal_linear_speedup"], linestyle="--", linewidth=1.8, label="Ideal Linear Speedup", color="#d62728")
    plt.xticks(thread_counts, [str(t) for t in thread_counts])
    plt.title("CPU Thread Scaling vs. Ideal Linear Speedup (Batch Size = 32)")
    plt.xlabel("CPU Thread Count")
    plt.ylabel("Speedup (relative to 1 thread)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "thread_speedup.png"), dpi=160)
    plt.close()

    return rows


def task5_roofline_experiment():
    print("\n=== Task 5: Roofline-Style Micro-Benchmarks ===")
    gemm_sizes = [128, 256, 512, 1024, 2048]
    gemm_rows = []

    for n in gemm_sizes:
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        for _ in range(5):
            _ = torch.matmul(a, b)
        reps = 30 if n <= 1024 else 15
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = torch.matmul(a, b)
            times.append(time.perf_counter() - t0)
        med_t = float(np.percentile(times, 50))
        flops = 2.0 * (n ** 3)
        gflops = (flops / med_t) / 1e9
        # Арифметическая интенсивность GEMM: 2*N^3 FLOP / (3 * 4 * N^2 байт) = N / 6 FLOP/byte
        ai = n / 6.0
        gemm_rows.append({
            "matrix_n": n,
            "median_time_ms": round(med_t * 1000.0, 4),
            "achieved_gflops": round(gflops, 2),
            "arithmetic_intensity_flop_byte": round(ai, 2),
        })
        print(f"GEMM n={n:4d} | time: {med_t * 1000.0:8.3f} ms | {gflops:7.2f} GFLOP/s | AI: {ai:6.2f} FLOP/B")

    # Element-wise add: C = A + B для N = 16,777,216 float32 элементов (64 МБ на массив, 192 МБ трафика)
    N = 4096 * 4096
    x = torch.randn(N, dtype=torch.float32)
    y = torch.randn(N, dtype=torch.float32)
    for _ in range(10):
        _ = x + y
    add_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = x + y
        add_times.append(time.perf_counter() - t0)
    med_add_t = float(np.percentile(add_times, 50))
    bytes_moved = 3.0 * 4.0 * N
    bandwidth_gb_s = (bytes_moved / med_add_t) / 1e9
    add_gflops = (N / med_add_t) / 1e9
    add_ai = N / bytes_moved  # 1/12 = 0.0833 FLOP/byte

    print(
        f"Element-wise Add (N={N}) | time: {med_add_t * 1000.0:7.3f} ms | "
        f"Bandwidth: {bandwidth_gb_s:.2f} GB/s | {add_gflops:.2f} GFLOP/s | AI: {add_ai:.4f} FLOP/B"
    )

    df_gemm = pd.DataFrame(gemm_rows)
    df_gemm.to_csv(os.path.join(RESULTS_DIR, "roofline_gemm.csv"), index=False)

    # Строим наглядный Roofline-график
    peak_gflops_est = max(df_gemm["achieved_gflops"].max() * 1.15, 100.0)
    peak_bw_est = max(bandwidth_gb_s * 1.1, 50.0)
    ai_grid = np.logspace(-1.5, 3, 200)
    roofline_ceiling = np.minimum(peak_gflops_est, ai_grid * peak_bw_est)

    plt.figure(figsize=(8.5, 5))
    plt.loglog(ai_grid, roofline_ceiling, color="black", linewidth=2, label=f"Empirical Roofline (BW~{peak_bw_est:.0f} GB/s, Peak~{peak_gflops_est:.0f} GFLOP/s)")
    plt.scatter([add_ai], [add_gflops], color="#d62728", s=90, zorder=5, label=f"Element-wise Add (AI={add_ai:.2f}, Memory-Bound)")
    plt.scatter(
        df_gemm["arithmetic_intensity_flop_byte"],
        df_gemm["achieved_gflops"],
        color="#2ca02c",
        s=75,
        zorder=5,
        label="GEMM n=128..2048 (Transition -> Compute-Bound)",
    )
    for _, r in df_gemm.iterrows():
        plt.annotate(
            f"n={int(r['matrix_n'])}",
            (r["arithmetic_intensity_flop_byte"], r["achieved_gflops"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    plt.title("Roofline Model Classification: GEMM vs. Element-Wise Add")
    plt.xlabel("Arithmetic Intensity (FLOP / Byte)")
    plt.ylabel("Achieved Performance (GFLOP/s)")
    plt.legend(loc="lower right")
    plt.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roofline_plot.png"), dpi=160)
    plt.close()

    return {
        "gemm": gemm_rows,
        "elementwise_add": {
            "num_elements": N,
            "median_time_ms": round(med_add_t * 1000.0, 4),
            "achieved_bandwidth_gb_s": round(bandwidth_gb_s, 2),
            "achieved_gflops": round(add_gflops, 2),
            "arithmetic_intensity_flop_byte": round(add_ai, 4),
        },
    }


def task6_inference_carbon(model: nn.Module):
    print("\n=== Task 6: CodeCarbon Inference Energy & Emissions ===")
    model.eval()
    x = torch.randn(64, 1, 28, 28)
    n_batches = 200  # 12,800 изображений инференса для измеримого окна CodeCarbon

    tracker = EmissionsTracker(
        project_name="lab09_inference",
        output_dir=RESULTS_DIR,
        output_file="emissions_infer.csv",
        log_level="error",
        save_to_file=True,
    )
    tracker.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_batches):
            _ = model(x)
    dur = time.perf_counter() - t0
    emissions_kg = tracker.stop() or 0.0
    energy_kwh = getattr(tracker.final_emissions_data, "energy_consumed", 0.0)

    res = {
        "stage": f"Inference ({n_batches * 64} samples, bs=64)",
        "duration_sec": round(dur, 4),
        "energy_kwh": float(energy_kwh),
        "emissions_kg_co2eq": float(emissions_kg),
        "energy_per_1k_samples_wh": round((float(energy_kwh) * 1000.0) / (n_batches * 64 / 1000.0), 6),
    }
    print(f"Inference ({n_batches * 64} imgs): {dur:.3f} s | Energy: {energy_kwh:.6f} kWh | CO2eq: {emissions_kg:.6f} kg")
    return res


def task7_pytorch_vs_onnx(model: nn.Module, onnx_path: str):
    print("\n=== Task 7: PyTorch vs. ONNX Runtime (5 Trials x 100 Reps) ===")
    n_threads = 4
    torch.set_num_threads(n_threads)
    model.eval()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = n_threads
    sess_opts.inter_op_num_threads = 1
    ort_session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    x_torch = torch.randn(1, 1, 28, 28)
    x_numpy = x_torch.numpy()

    trials = 5
    pt_trial_p50, pt_trial_p95 = [], []
    ort_trial_p50, ort_trial_p95 = [], []

    for _trial in range(trials):
        with torch.no_grad():
            for _ in range(WARMUP):
                _ = model(x_torch)
            lats = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                _ = model(x_torch)
                lats.append((time.perf_counter() - t0) * 1000.0)
            pt_trial_p50.append(float(np.percentile(lats, 50)))
            pt_trial_p95.append(float(np.percentile(lats, 95)))

        for _ in range(WARMUP):
            _ = ort_session.run(None, {"input": x_numpy})
        lats_ort = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            _ = ort_session.run(None, {"input": x_numpy})
            lats_ort.append((time.perf_counter() - t0) * 1000.0)
        ort_trial_p50.append(float(np.percentile(lats_ort, 50)))
        ort_trial_p95.append(float(np.percentile(lats_ort, 95)))

    pt_mean = float(np.mean(pt_trial_p50))
    pt_std = float(np.std(pt_trial_p50, ddof=1))
    ort_mean = float(np.mean(ort_trial_p50))
    ort_std = float(np.std(ort_trial_p50, ddof=1))
    diff_ms = pt_mean - ort_mean
    combined_sd = float(np.sqrt(pt_std ** 2 + ort_std ** 2))
    exceeds_variation = abs(diff_ms) > (2.0 * combined_sd)
    speedup = pt_mean / ort_mean

    print(f"PyTorch p50 across {trials} trials: {pt_mean:.4f} ± {pt_std:.4f} ms (p95 mean: {np.mean(pt_trial_p95):.4f} ms)")
    print(f"ONNX RT p50 across {trials} trials: {ort_mean:.4f} ± {ort_std:.4f} ms (p95 mean: {np.mean(ort_trial_p95):.4f} ms)")
    print(f"Difference: {diff_ms:+.4f} ms ({speedup:.2f}x) | 2*combined_std={2*combined_sd:.4f} ms | Exceeds run-to-run variation: {exceeds_variation}")

    plt.figure(figsize=(7, 4.5))
    means = [pt_mean, ort_mean]
    stds = [pt_std, ort_std]
    labels = ["PyTorch CPU", "ONNX Runtime CPU"]
    bars = plt.bar(labels, means, yerr=stds, capsize=8, color=["#2b5c8f", "#2ca02c"], width=0.5, alpha=0.9)
    for bar, m, s in zip(bars, means, stds):
        plt.text(bar.get_x() + bar.get_width() / 2, m + s + 0.005, f"{m:.3f}±{s:.3f} ms", ha="center", fontsize=9)
    plt.title(f"PyTorch vs. ONNX Runtime Single-Sample Latency ({trials} Trials x {REPS} Reps)")
    plt.ylabel("p50 Latency (ms, lower is better)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pytorch_vs_onnx.png"), dpi=160)
    plt.close()

    return {
        "trials": trials,
        "reps_per_trial": REPS,
        "threads": n_threads,
        "pytorch_p50_mean_ms": round(pt_mean, 4),
        "pytorch_p50_std_ms": round(pt_std, 4),
        "pytorch_p95_mean_ms": round(float(np.mean(pt_trial_p95)), 4),
        "onnx_p50_mean_ms": round(ort_mean, 4),
        "onnx_p50_std_ms": round(ort_std, 4),
        "onnx_p95_mean_ms": round(float(np.mean(ort_trial_p95)), 4),
        "diff_ms": round(diff_ms, 4),
        "speedup_ratio": round(speedup, 3),
        "combined_std_ms": round(combined_sd, 4),
        "exceeds_run_to_run_variation": bool(exceeds_variation),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed(SEED)
    brand, max_threads = get_cpu_info()
    print(f"CPU: {brand} | Logical Cores: {max_threads}")

    device = torch.device("cpu")
    model, onnx_path, train_carbon = train_and_export_model(device)
    print(f"Training Carbon: {train_carbon}")

    t2 = task2_single_sample_latency(model)
    t3 = task3_batch_throughput(model)
    t4 = task4_cpu_thread_scaling(model, max_threads)
    t5 = task5_roofline_experiment()
    t6_infer = task6_inference_carbon(model)
    t7 = task7_pytorch_vs_onnx(model, onnx_path)

    summary = {
        "cpu_brand": brand,
        "logical_cores": max_threads,
        "task2_single_sample": t2,
        "task3_batch_scaling": t3,
        "task4_thread_scaling": t4,
        "task5_roofline": t5,
        "task6_carbon": {"training": train_carbon, "inference": t6_infer},
        "task7_framework_comparison": t7,
    }
    with open(os.path.join(RESULTS_DIR, "lab09_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved all results to lab09/results/lab09_summary.json")


if __name__ == "__main__":
    main()