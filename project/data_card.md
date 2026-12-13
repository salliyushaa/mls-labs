# Data Card: UCI Adult (Census Income) Dataset

## 1. Source & Provenance
- **Dataset Name:** Adult (Census Income), OpenML ID `1590` (`adult`, version `2`).
- **Original Source:** Extracted from the 1994 U.S. Census Bureau Current Population Survey (CPS) database by Ronny Kohavi and Barry Becker, donated to the UCI Machine Learning Repository (1996).
- **Access Method:** Programmatically ingested via `sklearn.datasets.fetch_openml(name='adult', version=2, as_frame=True)`.

## 2. License & Usage Terms
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Permitted Use:** Free for academic, research, and commercial benchmarking with attribution.

## 3. Dataset Size, Splits & Structure
- **Total Raw Instances:** `48,842` rows across `14` input attributes and `1` binary target (`<=50K` vs. `>50K`).
- **Partitioning & Cleaning:** Stratified `70/30` train/test split (`random_state=42`). Exact duplicates were removed from the training partition only (`34,189` $\to$ `34,165` rows), while the test set (`14,653` rows) remained completely untouched.
- **Processed Feature Space:** `107` features (`8` numeric features including `capital_net` and `hours_per_age`, plus `99` one-hot encoded categorical levels).
- **Missing Values:** Encoded as `'?'` in raw categorical attributes (`workclass`: `2,799`; `occupation`: `2,809`; `native-country`: `857`), imputed using training-set mode.

## 4. Known Biases, Limitations & Privacy Concerns
- **Class Imbalance:** Only ~`23.9%` of records belong to the positive class (`>50K`), making F1-score and ROC-AUC essential alongside accuracy.
- **Demographic & Historical Skew:** Collected in 1994; skewed toward male (~`67%`) and White (~`85%`) respondents, with substantially higher positive-income rates for men (~`30.4%`) than women (~`10.9%`). Models trained on these historical labels risk perpetuating gender and racial income disparities if deployed without fairness constraints.
- **Irreducible Label Noise:** Five identical 14-feature pairs (`10` rows) in the raw dataset carry conflicting `<=50K` / `>50K` labels due to unrecorded financial variables.
- **Privacy:** Direct personal identifiers are stripped and `age` is top-coded at `90`, though quasi-identifiers (`age`, `sex`, `race`, `occupation`, `native-country`) remain.