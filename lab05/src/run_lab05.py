import math
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1-3. Scalar Autograd Engine (Value)
# ---------------------------------------------------------------------------
class Value:
    def __init__(self, data: float, _children=(), _op: str = ""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return Value(other) + (-self)

    def __truediv__(self, other):
        return self * (other ** -1)

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "Only int/float exponents supported"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        if self.data >= 0:
            z = math.exp(-self.data)
            s = 1.0 / (1.0 + z)
        else:
            z = math.exp(self.data)
            s = z / (1.0 + z)
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += (s * (1.0 - s)) * out.grad

        out._backward = _backward
        return out

    def log(self):
        eps = 1e-12
        val = max(self.data, eps)
        out = Value(math.log(val), (self,), "log")

        def _backward():
            self.grad += (1.0 / val) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# ---------------------------------------------------------------------------
# 4. Verify against PyTorch autograd & numerical gradients
# ---------------------------------------------------------------------------
def verify_gradients(results_dir: str) -> pd.DataFrame:
    a_np = np.array([1.5, -2.0, 0.7, 3.2], dtype=np.float64)
    b_np = np.array([-0.5, -1.2, 2.1, -0.8], dtype=np.float64)
    c_np = np.array([0.3, 0.4, -2.5, 4.0], dtype=np.float64)

    # Custom Value engine: ((a * b + c) ** 2).relu().sum()
    a_val = [Value(x) for x in a_np]
    b_val = [Value(x) for x in b_np]
    c_val = [Value(x) for x in c_np]

    terms = [((ai * bi + ci) ** 2).relu() for ai, bi, ci in zip(a_val, b_val, c_val)]
    out_val = sum(terms[1:], terms[0])
    out_val.backward()

    # PyTorch autograd
    a_pt = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
    b_pt = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    c_pt = torch.tensor(c_np, dtype=torch.float64, requires_grad=True)
    out_pt = ((a_pt * b_pt + c_pt) ** 2).relu().sum()
    out_pt.backward()

    # Numerical finite differences
    eps = 1e-6
    def eval_fn(av, bv, cv):
        vals = np.maximum((av * bv + cv) ** 2, 0.0)
        return float(np.sum(vals))

    records = []
    for name, val_list, pt_tensor, arr in [
        ("a", a_val, a_pt, a_np),
        ("b", b_val, b_pt, b_np),
        ("c", c_val, c_pt, c_np),
    ]:
        for idx in range(len(arr)):
            arr_plus = arr.copy()
            arr_minus = arr.copy()
            arr_plus[idx] += eps
            arr_minus[idx] -= eps

            if name == "a":
                num_g = (eval_fn(arr_plus, b_np, c_np) - eval_fn(arr_minus, b_np, c_np)) / (2 * eps)
            elif name == "b":
                num_g = (eval_fn(a_np, arr_plus, c_np) - eval_fn(a_np, arr_minus, c_np)) / (2 * eps)
            else:
                num_g = (eval_fn(a_np, b_np, arr_plus) - eval_fn(a_np, b_np, arr_minus)) / (2 * eps)

            custom_g = val_list[idx].grad
            pt_g = float(pt_tensor.grad[idx].item())
            diff_pt = abs(custom_g - pt_g)
            diff_num = abs(custom_g - num_g)

            records.append({
                "variable": f"{name}[{idx}]",
                "custom_grad": custom_g,
                "pytorch_grad": pt_g,
                "numerical_grad": num_g,
                "abs_diff_vs_pytorch": diff_pt,
                "abs_diff_vs_numerical": diff_num,
            })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(results_dir, "gradient_verification.csv"), index=False)
    max_diff = max(df["abs_diff_vs_pytorch"].max(), df["abs_diff_vs_numerical"].max())
    print(f"[Gradient Verification] Max abs difference across all 12 scalars: {max_diff:.2e}")
    assert max_diff < 1e-6, f"Gradient verification failed: {max_diff} >= 1e-6"
    return df


# ---------------------------------------------------------------------------
# 5. Train tiny 2 -> 8 -> 1 model on make_moons: Custom Value vs PyTorch
# ---------------------------------------------------------------------------
class ScalarMLP:
    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = [[Value(rng.normal(0, 0.5)) for _ in range(8)] for _ in range(2)]
        self.b1 = [Value(0.0) for _ in range(8)]
        self.W2 = [Value(rng.normal(0, 0.5)) for _ in range(8)]
        self.b2 = Value(0.0)

    def parameters(self):
        params = []
        for row in self.W1:
            params.extend(row)
        params.extend(self.b1)
        params.extend(self.W2)
        params.append(self.b2)
        return params

    def forward_single(self, x0: float, x1: float) -> Value:
        h = []
        for j in range(8):
            z = self.W1[0][j] * x0 + self.W1[1][j] * x1 + self.b1[j]
            h.append(z.relu())
        out_logit = sum((self.W2[j] * h[j] for j in range(8)), self.b2)
        return out_logit.sigmoid()


def benchmark_moons_training(results_dir: str) -> pd.DataFrame:
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_sub, y_sub = X_train[:200], y_train[:200]
    epochs = 15
    lr = 0.1

    def train_scalar_once():
        model = ScalarMLP(seed=42)
        params = model.parameters()
        n = len(X_sub)
        for _ in range(epochs):
            for p in params:
                p.grad = 0.0
            total_loss = Value(0.0)
            for i in range(n):
                pred = model.forward_single(float(X_sub[i, 0]), float(X_sub[i, 1]))
                yi = float(y_sub[i])
                loss_i = -(yi * pred.log() + (1.0 - yi) * (1.0 - pred).log())
                total_loss = total_loss + loss_i
            mean_loss = total_loss * (1.0 / n)
            mean_loss.backward()
            for p in params:
                p.data -= lr * p.grad

        correct = 0
        for i in range(len(X_test)):
            prob = model.forward_single(float(X_test[i, 0]), float(X_test[i, 1])).data
            if (1 if prob >= 0.5 else 0) == int(y_test[i]):
                correct += 1
        return correct / len(X_test)

    # Warm-up + 5 timed runs for Scalar Value Engine
    _ = train_scalar_once()
    scalar_times_ms = []
    scalar_acc = 0.0
    for _ in range(5):
        t0 = time.perf_counter()
        scalar_acc = train_scalar_once()
        t1 = time.perf_counter()
        scalar_times_ms.append((t1 - t0) * 1000.0)

    # PyTorch vectorized equivalent on the exact same data & epochs
    X_sub_pt = torch.tensor(X_sub, dtype=torch.float32)
    y_sub_pt = torch.tensor(y_sub, dtype=torch.float32).unsqueeze(1)
    X_test_pt = torch.tensor(X_test, dtype=torch.float32)

    def train_pytorch_once():
        torch.manual_seed(42)
        net = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )
        criterion = nn.BCELoss()
        optimizer = torch.optim.SGD(net.parameters(), lr=lr)
        for _ in range(epochs):
            optimizer.zero_grad()
            preds = net(X_sub_pt)
            loss = criterion(preds, y_sub_pt)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            test_preds = (net(X_test_pt).squeeze(1).numpy() >= 0.5).astype(int)
        return float(np.mean(test_preds == y_test))

    _ = train_pytorch_once()
    pt_times_ms = []
    pt_acc = 0.0
    for _ in range(5):
        t0 = time.perf_counter()
        pt_acc = train_pytorch_once()
        t1 = time.perf_counter()
        pt_times_ms.append((t1 - t0) * 1000.0)

    med_scalar = float(np.median(scalar_times_ms))
    med_pt = float(np.median(pt_times_ms))
    speedup = round(med_scalar / med_pt, 1)

    df = pd.DataFrame([
        {
            "framework": "Custom Scalar Value Engine (Python)",
            "median_train_time_ms": round(med_scalar, 3),
            "test_accuracy": round(scalar_acc, 4),
            "relative_slowdown_vs_pytorch": f"{speedup}x",
        },
        {
            "framework": "PyTorch Vectorized Autograd (C++/ATen)",
            "median_train_time_ms": round(med_pt, 3),
            "test_accuracy": round(pt_acc, 4),
            "relative_slowdown_vs_pytorch": "1.0x",
        },
    ])
    df.to_csv(os.path.join(results_dir, "moons_training_benchmark.csv"), index=False)
    print("\n[Make Moons 2->8->1 Training Benchmark (Median of 5 runs)]:")
    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 6. PyTorch Graph Inspection, Eager vs Compiled/Traced, and Tensor Contiguity
# ---------------------------------------------------------------------------
class SmallBenchmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def benchmark_execution_and_contiguity(results_dir: str):
    torch.manual_seed(42)
    model = SmallBenchmarkNet().eval()
    x_sample = torch.randn(256, 64)

    # Graph inspection via TorchScript trace
    traced_model = torch.jit.trace(model, x_sample)
    graph_str = str(traced_model.graph)
    with open(os.path.join(results_dir, "traced_graph.txt"), "w", encoding="utf-8") as f:
        f.write(graph_str)
    print("\n[PyTorch Graph Inspection (TorchScript IR excerpt)]:")
    print("\n".join(graph_str.splitlines()[:12]))

    # Attempt torch.compile; fallback cleanly to torch.jit.trace if unsupported on platform
    compiled_label = "torch.compile"
    try:
        compiled_model = torch.compile(model)
        with torch.no_grad():
            _ = compiled_model(x_sample)
    except Exception as e:
        compiled_label = f"torch.jit.trace (compile fallback: {type(e).__name__})"
        compiled_model = traced_model

    def time_callable(fn, inp, n_runs: int = 100) -> float:
        with torch.no_grad():
            for _ in range(10):
                _ = fn(inp)
            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = fn(inp)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)
        return float(np.median(times))

    eager_ms = time_callable(model, x_sample, n_runs=100)
    traced_ms = time_callable(traced_model, x_sample, n_runs=100)
    compiled_ms = time_callable(compiled_model, x_sample, n_runs=100)

    exec_df = pd.DataFrame([
        {"execution_mode": "Eager Mode", "median_latency_ms": round(eager_ms, 5)},
        {"execution_mode": "TorchScript Traced (torch.jit.trace)", "median_latency_ms": round(traced_ms, 5)},
        {"execution_mode": compiled_label, "median_latency_ms": round(compiled_ms, 5)},
    ])
    exec_df.to_csv(os.path.join(results_dir, "execution_modes.csv"), index=False)
    print("\n[Eager vs. Traced / Compiled Execution (Batch 256, Median of 100 runs)]:")
    print(exec_df.to_string(index=False))

    # Tensor layout & contiguity benchmark
    t_base = torch.randn(1024, 1024)
    t_noncontig = t_base.transpose(0, 1)
    t_contig_copy = t_noncontig.contiguous()

    print("\n[Tensor Layout Inspection]:")
    print(f"  Base tensor     -> shape={tuple(t_base.shape)}, dtype={t_base.dtype}, stride={t_base.stride()}, is_contiguous={t_base.is_contiguous()}")
    print(f"  Transposed view -> shape={tuple(t_noncontig.shape)}, dtype={t_noncontig.dtype}, stride={t_noncontig.stride()}, is_contiguous={t_noncontig.is_contiguous()}")

    def bench_tensor_op(tensor: torch.Tensor, n_runs: int = 100) -> float:
        for _ in range(10):
            _ = (tensor * 2.0 + 1.0).reshape(-1).sum()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = (tensor * 2.0 + 1.0).reshape(-1).sum()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
        return float(np.median(times))

    contig_op_ms = bench_tensor_op(t_contig_copy, n_runs=100)
    noncontig_op_ms = bench_tensor_op(t_noncontig, n_runs=100)
    overhead_ratio = round(noncontig_op_ms / contig_op_ms, 2)

    contig_df = pd.DataFrame([
        {
            "tensor_layout": "Contiguous Tensor (stride=(1024, 1))",
            "is_contiguous": True,
            "median_op_latency_ms": round(contig_op_ms, 5),
            "slowdown_factor": "1.00x",
        },
        {
            "tensor_layout": "Non-Contiguous Transposed View (stride=(1, 1024))",
            "is_contiguous": False,
            "median_op_latency_ms": round(noncontig_op_ms, 5),
            "slowdown_factor": f"{overhead_ratio}x",
        },
    ])
    contig_df.to_csv(os.path.join(results_dir, "contiguity_benchmark.csv"), index=False)
    print("\n[Tensor Contiguity Benchmark (1024x1024, Median of 100 runs)]:")
    print(contig_df.to_string(index=False))


def main():
    set_seeds(42)
    results_dir = "lab05/results"
    os.makedirs(results_dir, exist_ok=True)

    verify_gradients(results_dir)
    benchmark_moons_training(results_dir)
    benchmark_execution_and_contiguity(results_dir)


if __name__ == "__main__":
    main()