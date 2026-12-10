# Lab 4: Data Pipeline and Quality

## 1. Goal & Problem Definition
Build a reproducible, leakage-free data ingestion, validation, cleaning, and feature engineering pipeline for tabular income classification on the UCI Adult dataset.

- **Inputs:** `14` demographic and employment attributes (`6` numerical, `8` categorical).
- **Output:** Binary classification target predicting whether annual income exceeds `$50,000` (`>50K` vs. `<=50K`).
- **Success Metrics:** Test **F1-score** (primary, due to ~24% positive class imbalance) and **Accuracy**.
- **Constraints:** Strict zero data leakage between training and test partitions (all imputers, percentile clippers, scalers, and deduplication fit/applied strictly on train), single-command reproducibility (`python lab04/src/run_lab04.py`), and cryptographic data versioning via SHA256.

## 2. Method
- **Ingestion:** Loaded raw OpenML `adult` v2 (`48,842` rows, `15` columns) without mutating values.
- **Schema & Quality Validation:** Verified exact data types (`int` vs. `category`), enforced domain bounds (`age` $\in [17, 90]$, `hours-per-week` $\in [1, 99]$, `capital-gain` $\in [0, 99999]$, `capital-loss` $\in [0, 4356]$), cataloged `'?'` missing tokens, and counted exact and feature-only duplicates without silently dropping rows.
- **Leakage-Free Cleaning & Feature Engineering:** Performed a stratified `70/30` split (`random_state=42`) prior to any transformation (`34,189` train / `14,653` test rows). Removed `24` exact duplicates from the training split only (`34,189 -> 34,165` rows) while leaving the test split completely untouched (`14,653` rows). Fit median imputation, `1st/99th` percentile outlier clipping, standard scaling, and mode+one-hot categorical encoding strictly on train. Engineered two domain features (`capital_net = capital-gain - capital-loss` and `hours_per_age = hours-per-week / max(age - 16, 1)`) and evaluated a `LogisticRegression(max_iter=1000, random_state=42)` baseline before and after adding them.
- **Label-Quality Audit & Artifacts:** Audited the full dataset for identical 14-feature records carrying conflicting income labels, manually verified `50` random records against the UCI data dictionary, saved `results/preprocessor.joblib`, logged the processed dataset SHA256 hash in `config.yaml`, and documented governance metadata in `data_card.md`.

## 3. Results

### Raw Data Validation & Label-Quality Audit

| Check Category | Metric / Rule | Observed Result |
| :--- | :--- | :---: |
| **Ingestion Shape** | Expected `(48842, 15)` | `48,842` rows $\times$ `15` cols |
| **Range Violations** | `age [17,90]`, `hours [1,99]`, `capital-gain [0,99999]`, `capital-loss [0,4356]` | `0` violations across all 4 numeric columns |
| **Missing Values (`'?'`)** | `workclass`, `occupation`, `native-country` | `workclass`: `2,799`; `occupation`: `2,809`; `native-country`: `857` |
| **Duplicates (Full / Feature-Only)** | Exact 15-col vs. 14-feature duplicates | `52` full-row / `57` feature-only (`24` dropped in train) |
| **Label-Conflict Audit** | Identical 14-feature groups with conflicting `income` labels | `5` groups (`10` total rows) |
| **50-Row Manual Dictionary Check** | Impossible values (`age < 17`, `education-num` mismatch, simultaneous gain & loss) | `0` impossible values found |

### Feature Engineering Impact (`LogisticRegression` Baseline on Untouched Test Set)

| Feature Configuration | Transformed Feature Dim | Test Accuracy | Test F1-Score |
| :--- | :---: | :---: | :---: |
| **Without Derived Features (14 raw)** | 105 | 0.8540 | 0.6601 |
| **With Derived Features (+2 engineered)** | 107 | 0.8578 | 0.6696 |

- **Processed Dataset SHA256:** `b5dff1437b101988b3a28b06f629bd26c2d2a477957b7e69ac19597d918542c4` (stored in `lab04/config.yaml`).

## 4. Conclusions
1. **Splitting before cleaning eliminates statistical and duplicate leakage:** Removing `24` exact duplicates exclusively from the training partition (`34,189` $\to$ `34,165` rows) and fitting median imputers, `1st/99th` percentile outlier bounds, and scalers solely on train ensures the `14,653`-row test set remains an unbiased, untouched benchmark of real-world generalization.
2. **Domain-engineered features improve linear separability on imbalanced data:** Adding `capital_net` and `hours_per_age` increased test accuracy from `0.8540` to `0.8578` (`+0.38%`) and boosted test F1-score from `0.6601` to `0.6696` (`+0.95%`), giving the linear classifier explicit net-capital and age-normalized workload signals without adding significant dimensionality (`105` $\to$ `107` features).
3. **Label-conflict auditing reveals irreducible noise in census records:** Although `0` range violations or impossible dictionary values were detected in the 50-row audit, the full dataset contains `57` feature-only duplicates versus `52` exact duplicates—meaning `5` identical 14-feature pairs (`10` rows) carry conflicting `<=50K` and `>50K` labels due to unrecorded financial factors, highlighting why versioning artifacts with SHA256 hashes and documenting known limitations in `data_card.md` are essential for reproducible ML engineering.