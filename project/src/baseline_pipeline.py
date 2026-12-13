import hashlib
import json
import os
import random
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PercentileClipper(BaseEstimator, TransformerMixin):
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
    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["capital_net"] = df["capital-gain"] - df["capital-loss"]
        df["hours_per_age"] = df["hours-per-week"] / np.maximum(df["age"] - 16.0, 1.0)
        return df


def main():
    set_seeds(42)
    os.makedirs("data", exist_ok=True)
    os.makedirs("project/results", exist_ok=True)

    adult = fetch_openml(name="adult", version=2, as_frame=True, data_home="data")
    df_raw = adult.frame.copy()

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

    train_df = X_train_raw.copy()
    train_df["__target__"] = y_train_raw
    train_df = train_df.drop_duplicates().reset_index(drop=True)
    X_train = train_df.drop(columns=["__target__"])
    y_train = train_df["__target__"].values

    numeric_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week", "capital_net", "hours_per_age"]
    categorical_cols = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]

    preprocessor = Pipeline([
        ("derived", DerivedFeatureAdder()),
        ("features", ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clipper", PercentileClipper(0.01, 0.99)),
                ("scaler", StandardScaler()),
            ]), numeric_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical_cols),
        ])),
    ])

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test_raw)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_proc, y_train)

    y_pred = model.predict(X_test_proc)
    y_prob = model.predict_proba(X_test_proc)[:, 1]

    data_sha256 = hashlib.sha256(np.ascontiguousarray(X_train_proc, dtype=np.float64).tobytes()).hexdigest()

    metrics = {
        "project_stage": "Lab 08 Baseline Milestone",
        "dataset": "UCI Adult (OpenML v2)",
        "model": "LogisticRegression(max_iter=1000, random_state=42)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test_raw)),
        "processed_features": int(X_train_proc.shape[1]),
        "train_data_sha256": data_sha256,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    joblib.dump({"preprocessor": preprocessor, "model": model}, "project/results/baseline_model.joblib")
    with open("project/results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved project/results/baseline_model.joblib and project/results/metrics.json:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()