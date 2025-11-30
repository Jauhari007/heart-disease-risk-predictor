"""Train a LightGBM classifier on the combined heart disease dataset.

Saves model to `models/model.joblib` and a SHAP summary plot to `models/shap_summary.png`.
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import lightgbm as lgb
import joblib
import shap
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_FILE = os.path.join(ROOT, "data", "heart_disease_combined.csv")
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data(path):
    df = pd.read_csv(path)
    return df


def train():
    df = load_data(DATA_FILE)
    if df.shape[0] < 500:
        print("Warning: dataset has less than 500 samples; proceeding anyway.")

    X = df.drop(columns=["target"])
    y = df["target"]

    # Simple preprocessing pipeline
    numeric_cols = X.columns.tolist()

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    X_proc = pipeline.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_proc, y, test_size=0.2, random_state=42, stratify=y
    )

    model = lgb.LGBMClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }

    print("Training metrics:")
    print(json.dumps(metrics, indent=2))

    # Save model and pipeline
    joblib.dump({"pipeline": pipeline, "model": model}, os.path.join(MODELS_DIR, "model.joblib"))
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    # SHAP summary plot (use TreeExplainer)
    explainer = shap.TreeExplainer(model)
    # use a small sample to speed up SHAP
    X_for_shap = X_test if X_test.shape[0] <= 500 else X_test[:500]
    shap_values = explainer.shap_values(X_for_shap)

    # Feature names come from original X columns
    feat_names = list(X.columns)
    plt.figure(figsize=(8, 6))
    # For binary classification, shap_values is list [neg, pos] — use pos
    try:
        shap.summary_plot(shap_values[1], X_for_shap, feature_names=feat_names, show=False)
    except Exception:
        shap.summary_plot(shap_values, X_for_shap, feature_names=feat_names, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "shap_summary.png"))
    plt.close()

    print("Saved model and SHAP summary to models/")


if __name__ == "__main__":
    train()
