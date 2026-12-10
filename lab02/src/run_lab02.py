import os
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TwoLayerMLP:
    """Two-hidden-layer MLP from scratch using NumPy: 64 -> W -> ReLU -> W -> ReLU -> 10 -> Softmax."""

    def __init__(self, input_dim: int = 64, hidden_dim: int = 16, output_dim: int = 10, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.01, size=(input_dim, hidden_dim))
        self.b1 = np.zeros((hidden_dim,), dtype=np.float64)

        self.W2 = rng.normal(0.0, 0.01, size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros((hidden_dim,), dtype=np.float64)

        self.W3 = rng.normal(0.0, 0.01, size=(hidden_dim, output_dim))
        self.b3 = np.zeros((output_dim,), dtype=np.float64)

        self.cache = {}

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X: np.ndarray) -> np.ndarray:
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)

        Z2 = A1 @ self.W2 + self.b2
        A2 = self.relu(Z2)

        Z3 = A2 @ self.W3 + self.b3
        P = self.softmax(Z3)

        self.cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3, "P": P}
        return P

    @staticmethod
    def compute_loss(P: np.ndarray, Y_onehot: np.ndarray) -> float:
        N = Y_onehot.shape[0]
        eps = 1e-12
        P_clipped = np.clip(P, eps, 1.0 - eps)
        return float(-np.sum(Y_onehot * np.log(P_clipped)) / N)

    def backward(self, Y_onehot: np.ndarray) -> dict:
        N = Y_onehot.shape[0]
        X = self.cache["X"]
        Z1, A1 = self.cache["Z1"], self.cache["A1"]
        Z2, A2 = self.cache["Z2"], self.cache["A2"]
        P = self.cache["P"]

        # Output layer gradient (Softmax + Cross-Entropy derivative)
        dZ3 = (P - Y_onehot) / N
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0)

        # Hidden layer 2
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (Z2 > 0).astype(np.float64)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        # Hidden layer 1
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (Z1 > 0).astype(np.float64)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def step(self, grads: dict, lr: float):
        self.W1 -= lr * grads["W1"]
        self.b1 -= lr * grads["b1"]
        self.W2 -= lr * grads["W2"]
        self.b2 -= lr * grads["b2"]
        self.W3 -= lr * grads["W3"]
        self.b3 -= lr * grads["b3"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.forward(X)
        return np.argmax(probs, axis=1)


def run_gradient_check(X_sample: np.ndarray, Y_sample: np.ndarray, eps: float = 1e-5) -> pd.DataFrame:
    model = TwoLayerMLP(hidden_dim=16, seed=42)
    # Warm-up 1 step so activations move slightly away from the exact ReLU kink at 0
    _ = model.forward(X_sample)
    model.step(model.backward(Y_sample), lr=0.1)

    _ = model.forward(X_sample)
    grads = model.backward(Y_sample)

    rng = np.random.default_rng(42)
    param_names = ["W1", "W2", "W3"]
    records = []

    for i in range(10):
        p_name = param_names[i % len(param_names)]
        param = getattr(model, p_name)
        grad_analytic_arr = grads[p_name]

        # Pick from active weights (away from dead ReLU zero-gradient entries)
        nonzero_indices = np.argwhere(np.abs(grad_analytic_arr) > 1e-5)
        if len(nonzero_indices) > 0:
            idx = tuple(nonzero_indices[rng.integers(0, len(nonzero_indices))])
        else:
            idx = tuple(rng.integers(0, dim) for dim in param.shape)

        orig_val = param[idx]

        # f(theta + eps)
        param[idx] = orig_val + eps
        loss_plus = model.compute_loss(model.forward(X_sample), Y_sample)

        # f(theta - eps)
        param[idx] = orig_val - eps
        loss_minus = model.compute_loss(model.forward(X_sample), Y_sample)

        # Restore parameter
        param[idx] = orig_val

        grad_num = (loss_plus - loss_minus) / (2.0 * eps)
        grad_ana = float(grad_analytic_arr[idx])
        denom = max(abs(grad_num) + abs(grad_ana), 1e-12)
        rel_error = abs(grad_ana - grad_num) / denom

        records.append({
            "check_id": i + 1,
            "param": f"{p_name}{idx}",
            "analytic_grad": grad_ana,
            "numerical_grad": grad_num,
            "relative_error": rel_error,
            "passed": rel_error < 1e-6,
        })

    return pd.DataFrame(records)
def benchmark_passes(X_batch: np.ndarray, Y_batch: np.ndarray, widths=(16, 64), n_runs: int = 100) -> pd.DataFrame:
    timing_records = []
    for W in widths:
        model = TwoLayerMLP(hidden_dim=W, seed=42)

        # Warm-up
        _ = model.forward(X_batch)
        _ = model.backward(Y_batch)

        fwd_times_ms = []
        bwd_times_ms = []

        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model.forward(X_batch)
            t1 = time.perf_counter()
            fwd_times_ms.append((t1 - t0) * 1000.0)

            t2 = time.perf_counter()
            _ = model.backward(Y_batch)
            t3 = time.perf_counter()
            bwd_times_ms.append((t3 - t2) * 1000.0)

        med_fwd = float(np.median(fwd_times_ms))
        med_bwd = float(np.median(bwd_times_ms))
        ratio = round(med_bwd / med_fwd, 2) if med_fwd > 0 else 0.0

        timing_records.append({
            "hidden_width_W": W,
            "batch_size": X_batch.shape[0],
            "forward_median_ms": round(med_fwd, 5),
            "backward_median_ms": round(med_bwd, 5),
            "backward_to_forward_ratio": ratio,
        })

    return pd.DataFrame(timing_records)


def main():
    set_seeds(42)
    results_dir = "lab02/results"
    os.makedirs(results_dir, exist_ok=True)

    # 1. Load & preprocess dataset
    digits = load_digits()
    X = digits.data.astype(np.float64) / 16.0
    y = digits.target
    num_classes = 10
    Y_onehot = np.eye(num_classes, dtype=np.float64)[y]

    X_train, X_test, Y_train, Y_test, y_train, y_test = train_test_split(
        X, Y_onehot, y, test_size=0.30, stratify=y, random_state=42
    )

    # 2 & 3. Sanity checks: output shape, row sum == 1 within 1e-6, initial loss ~ ln(10) = 2.3026
    sanity_model = TwoLayerMLP(hidden_dim=16, seed=42)
    P_init = sanity_model.forward(X_train[:32])
    assert P_init.shape == (32, 10), f"Expected (32, 10), got {P_init.shape}"
    row_sums = np.sum(P_init, axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), "Softmax rows do not sum to 1 within 1e-6"
    init_loss = sanity_model.compute_loss(P_init, Y_train[:32])
    print(f"Sanity Check -> Output shape: {P_init.shape}, Max row sum diff: {np.max(np.abs(row_sums - 1.0)):.2e}, Initial loss: {init_loss:.4f} (ln(10)={np.log(10):.4f})")

    # 4. Gradient Checking (10 random weights, eps=1e-5)
    # 4. Gradient Checking (10 random weights, eps=1e-5)
    grad_df = run_gradient_check(X_train[:1], Y_train[:1], eps=1e-5)
    grad_df.to_csv(os.path.join(results_dir, "gradient_check.csv"), index=False)
    passed_count = int(grad_df["passed"].sum())
    print(f"\nGradient Check Passed: {passed_count}/10 weights (< 1e-6 relative error)")
    print(grad_df.to_string(index=False))
    assert passed_count >= 9, f"Gradient check failed: only {passed_count}/10 passed!"

    # 5. Training Loop across lrs [0.001, 0.01, 0.1] and widths [16, 64]
    learning_rates = [0.001, 0.01, 0.1]
    widths = [16, 64]
    epochs = 50
    batch_size = 32
    n_train = X_train.shape[0]

    summary_rows = []
    loss_histories = {}

    for W in widths:
        for lr in learning_rates:
            model = TwoLayerMLP(hidden_dim=W, seed=42)
            rng = np.random.default_rng(42)
            epoch_losses = []

            for epoch in range(1, epochs + 1):
                perm = rng.permutation(n_train)
                X_shuf = X_train[perm]
                Y_shuf = Y_train[perm]

                batch_losses = []
                for start in range(0, n_train, batch_size):
                    Xb = X_shuf[start:start + batch_size]
                    Yb = Y_shuf[start:start + batch_size]

                    Pb = model.forward(Xb)
                    loss_b = model.compute_loss(Pb, Yb)
                    batch_losses.append(loss_b * Xb.shape[0])

                    grads = model.backward(Yb)
                    model.step(grads, lr)

                epoch_loss = sum(batch_losses) / n_train
                epoch_losses.append(epoch_loss)

            loss_histories[(W, lr)] = epoch_losses
            y_pred_test = model.predict(X_test)
            test_acc = round(float(np.mean(y_pred_test == y_test)), 4)

            summary_rows.append({
                "hidden_width_W": W,
                "learning_rate": lr,
                "final_train_loss": round(epoch_losses[-1], 4),
                "test_accuracy": test_acc,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(results_dir, "training_summary.csv"), index=False)
    print("\nTraining Summary (50 epochs, batch_size=32):")
    print(summary_df.to_string(index=False))

    # Plot loss curves to results/loss_curves.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for idx, W in enumerate(widths):
        ax = axes[idx]
        for lr in learning_rates:
            ax.plot(range(1, epochs + 1), loss_histories[(W, lr)], label=f"lr = {lr}", linewidth=2)
        ax.set_title(f"Hidden Width W = {W}")
        ax.set_xlabel("Epoch")
        if idx == 0:
            ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    plt.suptitle("Training Loss Curves on Digits Dataset (50 Epochs, Batch Size 32)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "loss_curves.png"), dpi=200)
    plt.close()

    # 6. Timing forward vs backward separately (median of 100 runs)
    timing_df = benchmark_passes(X_train[:32], Y_train[:32], widths=(16, 64), n_runs=100)
    timing_df.to_csv(os.path.join(results_dir, "timing_breakdown.csv"), index=False)
    print("\nForward vs. Backward Timing (Batch Size 32, Median of 100 runs):")
    print(timing_df.to_string(index=False))


if __name__ == "__main__":
    main()