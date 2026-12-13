# Income Prediction ML System (UCI Adult)

## 1. Project Overview
An end-to-end, reproducible machine learning system designed to predict whether an individual's annual income exceeds **$50,000** based on demographic and employment attributes from the **UCI Adult (Census Income)** dataset (`OpenML v2`). The system enforces strict train/test isolation, automated data validation, domain feature engineering, and cryptographic artifact versioning.

## 2. System Architecture & Pipeline
1. **Data Ingestion:** Programmatically loads the raw `48,842`-row, `14`-feature dataset into `data/` without mutating source records.
2. **Leakage-Free Preprocessing (`src/baseline_pipeline.py`):**
   - **Stratified Split:** Splits data `70/30` (`34,189` train / `14,653` test, `random_state=42`) prior to any cleaning or statistical estimation.
   - **Deduplication:** Removes exact duplicates exclusively from the training partition (`34,189` $\to$ `34,165` rows), keeping the test partition completely untouched.
   - **Feature Engineering:** Computes deterministic domain features (`capital_net = capital-gain - capital-loss` and `hours_per_age = hours-per-week / max(age - 16, 1)`).
   - **Imputation, Clipping & Encoding:** Fits median imputation, `1st/99th` percentile outlier clipping, standard scaling (`8` numeric features), and most-frequent imputation + one-hot encoding (`8` categorical features) strictly on the training set, producing a `107`-dimensional feature matrix.
3. **Model & Artifacts:** Trains a regularized `LogisticRegression(max_iter=1000, random_state=42)` classifier and serializes the complete preprocessing + inference pipeline (`results/baseline_model.joblib`), evaluation metrics (`results/metrics.json`), and SHA256 data fingerprint.

## 3. Evaluation Results
Evaluated on the untouched `14,653`-sample stratified test set:

| Metric | Score |
| :--- | :---: |
| **Accuracy** | `0.8578` |
| **F1-Score** | `0.6696` |
| **Precision** | `0.7537` |
| **Recall** | `0.6024` |
| **ROC-AUC** | `0.9096` |

## 4. Project Structure
```text
project/
├── README.md
├── data_card.md
├── model_card.md
├── src/
│   └── baseline_pipeline.py
└── results/
    ├── baseline_model.joblib
    └── metrics.json