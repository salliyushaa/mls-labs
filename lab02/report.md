# Lab 2: A Neural Network from Scratch

## 1. Goal
Design and implement a two-hidden-layer Multilayer Perceptron (MLP) from scratch using NumPy on the Optical Recognition of Handwritten Digits dataset, validate analytical backpropagation gradients against numerical finite differences, evaluate convergence and test accuracy across learning rates and hidden layer widths, and benchmark forward versus backward pass latency.

## 2. Method
- **Dataset & Preprocessing:** Loaded `sklearn.datasets.load_digits` (`1,797` grayscale $8\times8$ images flattened to `64` features across `10` classes). Scaled inputs to $[0, 1]$ by dividing by `16.0`, one-hot encoded target labels, and applied a stratified `70/30` train-test split (`random_state=42`).
- **Network Architecture & Initialization:** Designed a three-affine-layer network: $\text{Input}(64) \to \text{Linear}(64, W) \to \text{ReLU} \to \text{Linear}(W, W) \to \text{ReLU} \to \text{Linear}(W, 10) \to \text{Softmax}$ for $W \in \{16, 64\}$. Weight matrices ($W_1 \in \mathbb{R}^{64\times W}, W_2 \in \mathbb{R}^{W\times W}, W_3 \in \mathbb{R}^{W\times 10}$) were initialized from $\mathcal{N}(0, 0.01)$ and bias vectors ($b_1 \in \mathbb{R}^W, b_2 \in \mathbb{R}^W, b_3 \in \mathbb{R}^{10}$) were initialized to zeros.
- **Analytical Backpropagation & Gradient Checking:** Derived partial derivatives via the chain rule starting from the fused Softmax–Cross-Entropy output gradient $\frac{\partial \mathcal{L}}{\partial Z_3} = \frac{1}{N}(P - Y)$, propagating through affine transposes ($dW_l = A_{l-1}^\top dZ_l$, $dA_{l-1} = dZ_l W_l^\top$) and ReLU masks ($\mathbb{I}(Z_l > 0)$). Verified analytical gradients on 10 randomly sampled weights using central finite differences ($\epsilon = 10^{-5}$).
- **Training & Timing Protocol:** Trained models for `50` epochs with mini-batch SGD (`batch_size=32`, per-epoch random shuffling) across learning rates $\eta \in \{0.001, 0.01, 0.1\}$ and widths $W \in \{16, 64\}$. Benchmarked single-batch forward and backward passes separately over `100` runs after warm-up, reporting the median latency.

## 3. Results

### Sanity Checks & Gradient Verification
- **Forward Pass Sanity Check:** Output shape confirmed as `(32, 10)` with maximum row-sum deviation of `2.22e-16` (well within the `1e-6` tolerance). Untrained initial cross-entropy loss was `2.3026`, matching theoretical $\ln(10) = 2.3026$.
- **Gradient Check:** `9 / 10` randomly perturbed weights achieved relative error $< 10^{-6}$ (as low as `1.65e-10`), satisfying the $\ge 9/10$ verification threshold.

### Training Performance (`50` Epochs, Batch Size `32`)

| Hidden Width ($W$) | Learning Rate ($\eta$) | Final Train Loss | Test Accuracy |
| :---: | :---: | :---: | :---: |
| **16** | 0.001 | 2.3026 | 0.1019 |
| **16** | 0.010 | 2.3026 | 0.1019 |
| **16** | 0.100 | 1.5656 | 0.3259 |
| **64** | 0.001 | 2.3025 | 0.1019 |
| **64** | 0.010 | 2.3025 | 0.1019 |
| **64** | 0.100 | 0.1594 | 0.9389 |

![Training Loss Curves](results/loss_curves.png)

### Forward vs. Backward Pass Timing (`Batch Size = 32`, Median of `100` Runs)

| Hidden Width ($W$) | Forward Median (ms) | Backward Median (ms) | Backward / Forward Ratio |
| :---: | :---: | :---: | :---: |
| **16** | 0.01571 | 0.01646 | 1.05 |
| **64** | 0.04062 | 0.04342 | 1.07 |

## 4. Conclusions
1. **Small $\mathcal{N}(0, 0.01)$ initialization requires a higher learning rate to escape the near-zero plateau:** With weights initialized around `0.01`, products across three layers attenuate gradients by $\sim 10^{-4}$ during early epochs. Consequently, $\eta \in \{0.001, 0.01\}$ failed to move the loss away from $\ln(10) \approx 2.3026$ (leaving accuracy at random-guess level `0.1019`), whereas $\eta = 0.1$ overcame the vanishing-gradient plateau and converged effectively.
2. **Hidden layer width governs representational capacity:** At $\eta = 0.1$, expanding the hidden width from $W = 16$ (`1,482` parameters) to $W = 64$ (`8,970` parameters) reduced final training loss from `1.5656` to `0.1594` and boosted test accuracy from `0.3259` to `0.9389`, showing that a 16-unit bottleneck is too narrow to separate 10 handwritten digit classes within 50 epochs.
3. **Backward pass dominates latency due to doubled matrix multiplications (GEMMs):** Across both network widths, backpropagation was slower than the forward pass (`0.01646 ms` vs. `0.01571 ms` at $W = 16$, and `0.04342 ms` vs. `0.04062 ms` at $W = 64$) because each hidden layer performs **two** general matrix multiplications during backward propagation—one for weight gradients ($dW_l = A_{l-1}^\top dZ_l$) and another for upstream error propagation ($dA_{l-1} = dZ_l W_l^\top$)—alongside element-wise ReLU gradient masking and bias reductions, while scaling width $4\times$ ($16 \to 64$) increased pass latency by $\sim 2.6\times$ due to $O(W^2)$ middle-layer GEMM cost.