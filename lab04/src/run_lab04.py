import hashlib
import json
import os
import random
import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clips numeric features to train-fitted [lower_q, upper_q] bounds without test leakage."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        self.lower_bounds_ = np.nanpercentile(X_arr, self.lower_q * 100.0, axis=0)
        self.upper_bounds_ = np.nanpercentile(X_arr, self.upper_q * 100.0, axis=0)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)


class DerivedFeatureAdder(BaseEstimator, TransformerMixin):
    """Adds deterministic domain features without fitting on target/test statistics."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if self.enabled:
            df["capital_net"] = df["capital-gain"] - df["capital-loss"]
            df["hours_per_age"] = df["hours-per-week"] / np.maximum(df["age"] - 16.0, 1.0)
        return df


def ingest_raw_data(cache_dir: str = "data") -> pd.DataFrame:
    """Step 2: Ingest raw UCI Adult dataset without modifying values."""
    os.makedirs(cache_dir, exist_ok=True)
    adult = fetch_openml(name="adult", version=2, as_frame=True, data_home=cache_dir)
    df_raw = adult.frame.copy()
    print(f"[Ingestion] Raw dataset loaded -> Rows: {df_raw.shape[0]}, Columns: {df_raw.shape[1]}")
    assert df_raw.shape == (48842, 15), f"Unexpected shape: {df_raw.shape}"
    return df_raw


def validate_raw_schema(df_raw: pd.DataFrame, config: dict) -> dict:
    """Step 3: Validate schema types, numeric ranges, missing '?' counts, and duplicates without dropping rows."""
    expected_types = {
        "age": "int",
        "workclass": "category",
        "fnlwgt": "int",
        "education": "category",
        "education-num": "int",
        "marital-status": "category",
        "occupation": "category",
        "relationship": "category",
        "race": "category",
        "sex": "category",
        "capital-gain": "int",
        "capital-loss": "int",
        "hours-per-week": "int",
        "native-country": "category",
        "class": "category",  # OpenML names the income column 'class'
    }

    type_report = {}
    for col, exp_type in expected_types.items():
        actual_dtype = str(df_raw[col].dtype)
        is_int_compatible = pd.api.types.is_numeric_dtype(df_raw[col]) and (
            df_raw[col].dropna() % 1 == 0
        ).all()
        is_cat_compatible = isinstance(df_raw[col].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(df_raw[col])
        passed = is_int_compatible if exp_type == "int" else is_cat_compatible
        type_report[col] = {"expected": exp_type, "actual_dtype": actual_dtype, "passed": bool(passed)}

    # Range checks
    ranges = config["schema"]["ranges"]
    range_violations = {}
    for col, (low, high) in ranges.items():
        below = int((df_raw[col] < low).sum())
        above = int((df_raw[col] > high).sum())
        range_violations[col] = {
            "min_allowed": low,
            "max_allowed": high,
            "actual_min": float(df_raw[col].min()),
            "actual_max": float(df_raw[col].max()),
            "below_min_count": below,
            "above_max_count": above,
            "total_violations": below + above,
        }

    # Missing value counts ('?' or NaN)
    missing_counts = {}
    for col in df_raw.columns:
        s_str = df_raw[col].astype(str)
        q_count = int((s_str == "?").sum())
        na_count = int(df_raw[col].isna().sum())
        missing_counts[col] = {"question_mark_count": q_count, "nan_count": na_count, "total_missing": q_count + na_count}

    # Exact duplicate rows across all 15 columns and feature-only duplicates
    feature_cols = [c for c in df_raw.columns if c != "class"]
    exact_full_dups = int(df_raw.duplicated().sum())
    feature_only_dups = int(df_raw.duplicated(subset=feature_cols).sum())

    report = {
        "row_count": int(df_raw.shape[0]),
        "column_count": int(df_raw.shape[1]),
        "schema_type_checks": type_report,
        "range_violations": range_violations,
        "missing_values": missing_counts,
        "exact_duplicate_rows": exact_full_dups,
        "feature_only_duplicate_rows": feature_only_dups,
    }

    print("\n[Validation] Summary:")
    print(f"  - Range violations: { {k: v['total_violations'] for k, v in range_violations.items()} }")
    non_zero_missing = {k: v["total_missing"] for k, v in missing_counts.items() if v["total_missing"] > 0}
    print(f"  - Columns with missing ('?'/NaN): {non_zero_missing}")
    print(f"  - Exact full-row duplicates: {exact_full_dups} | Feature-only duplicates: {feature_only_dups}")
    return report


def run_label_quality_audit(df_raw: pd.DataFrame, results_dir: str, seed: int = 42) -> dict:
    """Step 6: Duplicate-conflict audit on full dataset + 50-row manual dictionary verification."""
    feature_cols = [c for c in df_raw.columns if c != "class"]
    # Use observed=True so pandas does not allocate a full Cartesian product of unused category combinations
    label_nunique = df_raw.groupby(feature_cols, dropna=False, observed=True)["class"].nunique()
    conflicting_groups = label_nunique[label_nunique > 1]
    conflicting_group_count = int(len(conflicting_groups))

    if conflicting_group_count > 0:
        conflict_keys = conflicting_groups.reset_index()[feature_cols]
        merged_conflicts = df_raw.merge(conflict_keys, on=feature_cols, how="inner")
        conflicting_row_count = int(len(merged_conflicts))
    else:
        conflicting_row_count = 0

    # Draw 50 random rows for manual inspection against data dictionary
    sample_50 = df_raw.sample(n=50, random_state=seed).copy()
    # Programmatic sanity verification of dictionary rules on the 50 sampled rows
    valid_age = sample_50["age"].between(17, 90)
    valid_hours = sample_50["hours-per-week"].between(1, 99)
    valid_cap_gain = sample_50["capital-gain"].between(0, 99999)
    valid_cap_loss = sample_50["capital-loss"].between(0, 4356)
    valid_edu_num = sample_50["education-num"].between(1, 16)
    # Check mutually exclusive capital-gain > 0 and capital-loss > 0
    valid_capital_logic = ~((sample_50["capital-gain"] > 0) & (sample_50["capital-loss"] > 0))

    sample_50["dictionary_check_passed"] = (
        valid_age & valid_hours & valid_cap_gain & valid_cap_loss & valid_edu_num & valid_capital_logic
    )
    sample_50.to_csv(os.path.join(results_dir, "audit_50_rows.csv"), index=True)

    audit_summary = {
        "duplicate_feature_groups_with_conflicting_labels": conflicting_group_count,
        "total_rows_in_conflicting_groups": conflicting_row_count,
        "random_sample_size": 50,
        "random_sample_impossible_values_found": int((~sample_50["dictionary_check_passed"]).sum()),
    }
    print("\n[Label Quality Audit]:")
    print(f"  - Duplicate feature groups with conflicting labels: {conflicting_group_count} ({conflicting_row_count} total rows)")
    print(f"  - 50 random rows dictionary check -> Impossible values found: {audit_summary['random_sample_impossible_values_found']}")
    return audit_summary


def build_preprocessor(numeric_cols: list, categorical_cols: list, include_derived: bool = True) -> Pipeline:
    """Step 4 & 5: Build leak-free preprocessing pipeline fit strictly on train split."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", PercentileClipper(lower_q=0.01, upper_q=0.99)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    active_num_cols = list(numeric_cols)
    if include_derived:
        active_num_cols += ["capital_net", "hours_per_age"]

    col_transformer = ColumnTransformer([
        ("num", num_pipe, active_num_cols),
        ("cat", cat_pipe, categorical_cols),
    ])

    return Pipeline([
        ("derived", DerivedFeatureAdder(enabled=include_derived)),
        ("features", col_transformer),
    ])


def compute_sha256_of_arrays(X_train_proc: np.ndarray, y_train: np.ndarray, X_test_proc: np.ndarray, y_test: np.ndarray) -> str:
    """Step 7: Deterministic SHA256 hash of processed train and test datasets."""
    hasher = hashlib.sha256()
    for arr in (
        np.ascontiguousarray(X_train_proc, dtype=np.float64),
        np.ascontiguousarray(y_train, dtype=np.int64),
        np.ascontiguousarray(X_test_proc, dtype=np.float64),
        np.ascontiguousarray(y_test, dtype=np.int64),
    ):
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def main():
    set_seeds(42)
    results_dir = "lab04/results"
    os.makedirs(results_dir, exist_ok=True)

    with open("lab04/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 2. Ingestion
    df_raw = ingest_raw_data(cache_dir="data")

    # 3. Validation
    val_report = validate_raw_schema(df_raw, config)

    # 6. Label-quality check
    audit_report = run_label_quality_audit(df_raw, results_dir, seed=42)
    val_report["label_quality_audit"] = audit_report

    with open(os.path.join(results_dir, "validation_report.json"), "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)

    # 4. Cleaning & Transformation (70/30 stratified split BEFORE cleaning)
    # Convert '?' to np.nan in features so SimpleImputer treats '?' as missing
    X_all = df_raw.drop(columns=["class"]).copy()
    for col in X_all.columns:
        if isinstance(X_all[col].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(X_all[col]):
            X_all[col] = X_all[col].astype(object).replace("?", np.nan)
        else:
            X_all[col] = pd.to_numeric(X_all[col])

    y_all = (df_raw["class"].astype(str).str.strip() == ">50K").astype(int).values

    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X_all, y_all, test_size=0.30, stratify=y_all, random_state=42
    )

    # Drop exact duplicates from TRAIN ONLY; keep TEST completely untouched
    train_combined = X_train_raw.copy()
    train_combined["__target__"] = y_train_raw
    before_dedup = len(train_combined)
    train_combined = train_combined.drop_duplicates().reset_index(drop=True)
    after_dedup = len(train_combined)
    print(f"\n[Cleaning] Train deduplication: {before_dedup} -> {after_dedup} rows (dropped {before_dedup - after_dedup}); Test untouched: {len(X_test_raw)} rows")

    X_train = train_combined.drop(columns=["__target__"])
    y_train = train_combined["__target__"].values

    numeric_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    categorical_cols = [
        "workclass", "education", "marital-status", "occupation",
        "relationship", "race", "sex", "native-country"
    ]

    # 5. Evaluate LogisticRegression baseline WITHOUT and WITH derived features
    comparison_rows = []
    final_preprocessor = None
    processed_sha256 = None

    for label, use_derived in [("Without Derived Features (14 raw)", False), ("With Derived Features (+2 engineered)", True)]:
        prep = build_preprocessor(numeric_cols, categorical_cols, include_derived=use_derived)
        X_train_proc = prep.fit_transform(X_train)
        X_test_proc = prep.transform(X_test_raw)

        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train_proc, y_train)
        y_pred = clf.predict(X_test_proc)

        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        f1 = round(float(f1_score(y_test, y_pred)), 4)

        comparison_rows.append({
            "feature_set": label,
            "transformed_dim": int(X_train_proc.shape[1]),
            "test_accuracy": acc,
            "test_f1": f1,
        })

        if use_derived:
            final_preprocessor = prep
            processed_sha256 = compute_sha256_of_arrays(X_train_proc, y_train, X_test_proc, y_test)

    # Save fitted preprocessor & update config YAML with SHA256 hash
    joblib.dump(final_preprocessor, os.path.join(results_dir, "preprocessor.joblib"))
    config["processed_data_sha256"] = processed_sha256
    config["processed_shapes"] = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test_raw)),
        "feature_columns": int(comparison_rows[-1]["transformed_dim"]),
    }
    with open("lab04/config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(results_dir, "baseline_comparison.csv"), index=False)

    print("\n[Baseline Evaluation]:")
    print(comp_df.to_string(index=False))
    print(f"\n[Reproducibility] Saved preprocessor.joblib & updated lab04/config.yaml")
    print(f"[Reproducibility] Processed dataset SHA256: {processed_sha256}")


if __name__ == "__main__":
    main()