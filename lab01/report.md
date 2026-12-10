# Lab 1: Environment and First System Measurements

## 1. Goal
Set up a reproducible Python environment with pinned dependencies, train two baseline classifiers (`LogisticRegression` and `RandomForestClassifier`) on the Breast Cancer Wisconsin dataset, measure their computational and memory footprints, and evaluate their deployment suitability across Cloud, Edge, Mobile, and TinyML hardware tiers.

## 2. Method
- **Environment & Reproducibility:** Created an isolated virtual environment (`Python 3.12.3`) with dependency versions pinned in `requirements.txt` and logged in `results/versions.txt`. Fixed global random seeds (`42`) across `random`, `numpy`, and `torch`.
- **Dataset & Split:** Loaded the built-in Breast Cancer Wisconsin dataset (`569` samples, `30` features) and performed a stratified `70/30` train-test split (`random_state=42`).
- **Models:** Trained `LogisticRegression(max_iter=1000, random_state=42)` and `RandomForestClassifier(n_estimators=100, random_state=42)` on raw unscaled features as specified.
- **System Measurements:**
  - *Training time:* Executed 1 warm-up fit followed by 5 timed runs, reporting the median latency.
  - *Inference latency:* Executed 1 warm-up single-sample prediction followed by 100 timed single-sample predictions, reporting the median latency.
  - *Model size:* Serialized trained estimators via `joblib.dump` and measured disk size in bytes and KB.
  - *Peak memory:* Tracked resident set size (RSS) via `psutil.Process().memory_info().rss` during training and inference.

## 3. Results

### Model Performance & System Cost

| Model | Test Accuracy | Median Train Time (ms) | Median Single-Sample Inference (ms) | Model Size (Bytes) | Model Size (KB) | Peak Train RSS (MB) | Peak Inference RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | 0.9415 | 102.7517 | 0.0190 | 1,103 | 1.08 | 256.97 | 156.31 |
| **RandomForestClassifier** | 0.9357 | 60.1052 | 0.8727 | 290,905 | 284.09 | 161.19 | 150.52 |

### Deployment Suitability Against Hardware Budgets

| Deployment Tier | Memory Budget | Latency Budget | Model Size Budget | LogisticRegression Fit | RandomForestClassifier Fit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cloud** | $\ge 1\text{ GB}$ | $\le 100\text{ ms}$ | $\le 500\text{ MB}$ | **Pass** (latency `0.019 ms`, size `1.08 KB`) | **Pass** (latency `0.873 ms`, size `284.09 KB`) |
| **Edge** | $256\text{--}1024\text{ MB}$ | $\le 50\text{ ms}$ | $\le 50\text{ MB}$ | **Pass** (peak RSS `256.97 MB`, latency `0.019 ms`, size `1.08 KB`) | **Pass** (peak RSS `161.19 MB`, latency `0.873 ms`, size `284.09 KB`) |
| **Mobile** | $64\text{--}256\text{ MB}$ | $\le 20\text{ ms}$ | $\le 10\text{ MB}$ | **Pass for inference** (inference RSS `156.31 MB` $\le 256\text{ MB}$, latency `0.019 ms`, size `1.08 KB`; on-device training slightly exceeds budget at `256.97 MB`) | **Pass** (peak RSS `161.19 MB`, latency `0.873 ms`, size `284.09 KB`) |
| **TinyML** | $\le 256\text{ KB}$ | $\le 10\text{ ms}$ | $\le 100\text{ KB}$ | **Conditional / C-port only** (weights `1.08 KB` and latency `0.019 ms` fit TinyML, but Python RSS of `156.31 MB` exceeds `256 KB`; requires exporting weights to static C/C++ without Python) | **Fail** (serialized size `284.09 KB` exceeds the `100 KB` storage cap, and Python RSS exceeds `256 KB`) |

## 4. Conclusions
1. **Inference latency vs. training time trade-off:** On unscaled features, `LogisticRegression` took longer to train (`102.75 ms` vs. `60.11 ms`) because `lbfgs` hit the `1000`-iteration limit without convergence, yet its single-sample inference latency (`0.0190 ms`) is roughly **46 times faster** than `RandomForestClassifier` (`0.8727 ms`), which must traverse 100 decision trees per prediction.
2. **Serialization footprint scales sharply with ensemble size:** Both models achieved comparable test accuracy (`0.9415` vs. `0.9357`), but storing 100 decision trees required `290,905 bytes` (`284.09 KB`)—over **260 times larger** than `LogisticRegression` (`1,103 bytes` / `1.08 KB`), immediately disqualifying the Random Forest from TinyML storage limits ($\le 100\text{ KB}$).
3. **Python runtime overhead dominates RSS memory:** Although serialized model weights are under `300 KB`, the process RSS stayed between `150.52 MB` and `256.97 MB` due to the Python interpreter and loaded libraries (`scikit-learn`, `numpy`, `torch`). Both models fit Cloud, Edge, and Mobile inference budgets, while TinyML deployment ($\le 256\text{ KB}$ RAM) is only viable for `LogisticRegression` if ported to bare-metal C/C++ without a Python runtime.