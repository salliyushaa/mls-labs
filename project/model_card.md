# Model Card: Baseline Income Classifier (UCI Adult)

## 1. Model Details
- **Model Name:** UCI Adult Tabular Income Baseline (`LogisticRegression`).
- **Version / Stage:** `v1.0` (Initial Baseline Milestone, serialized in `results/baseline_model.joblib`).
- **Architecture:** `scikit-learn` `Pipeline` combining deterministic domain feature engineering (`capital_net`, `hours_per_age`), median/mode imputation, `1st/99th` percentile outlier clipping, standard scaling, one-hot encoding (`107` total features), and L2-regularized `LogisticRegression(max_iter=1000, random_state=42)`.
- **Training Data Fingerprint (SHA256):** `47ae3d45ebf3d57001a995eaa7e3842f552e364b5342e5f9a6d816fc192f867f`.

## 2. Intended Use & Out-of-Scope Applications
- **Intended Use:** Academic benchmarking of reproducible, leakage-free tabular ML pipelines, serving optimization, and monitoring workflows.
- **Out-of-Scope Use:** Must **not** be used for real-world credit scoring, hiring, insurance underwriting, or automated socioeconomic decision-making, as it relies on 1994 U.S. census records and lacks fairness calibration.

## 3. Quantitative Evaluation (Untouched Test Set, `14,653` Rows)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Accuracy** | `0.8578` | Overall classification accuracy across both classes |
| **F1-Score** | `0.6696` | Primary metric for imbalanced positive class (`>50K`) |
| **Precision** | `0.7537` | High precision at default `0.5` probability threshold |
| **Recall** | `0.6024` | Conservative recall on `>50K` earners |
| **ROC-AUC** | `0.9096` | Strong rank-ordering discrimination across thresholds |

## 4. Limitations & Ethical Considerations
- **Linear Decision Boundary:** `LogisticRegression` captures additive log-odds relationships well (`0.9096` ROC-AUC) but cannot model complex non-linear feature interactions without manual feature engineering or tree/neural architectures.
- **Fairness & Bias Propagation:** Because the training data reflects 1994 demographic disparities and includes sensitive attributes (`sex`, `race`), predictions exhibit disparate impact across demographic subgroups.
- **Temporal Drift:** Income thresholds (`$50,000` in 1994 dollars) and occupational distributions do not reflect modern economic conditions.