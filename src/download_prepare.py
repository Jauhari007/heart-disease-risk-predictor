"""Download and prepare UCI Heart Disease processed.* datasets.

This script fetches the processed files from the UCI repository, concatenates
them, applies simple cleaning, converts the target to binary (0 vs 1), and
saves `data/heart_disease_combined.csv`.
"""
import os
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

FILES = [
    "processed.cleveland.data",
    "processed.hungarian.data",
    "processed.switzerland.data",
    "processed.va.data",
]

BASE = "http://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"

COLS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]


def fetch_file(url: str) -> pd.DataFrame:
    print(f"Fetching {url}")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    # files are comma-separated, missing values use '?'
    from io import StringIO

    s = StringIO(r.text)
    df = pd.read_csv(s, header=None, names=COLS, na_values="?")
    return df


def main():
    frames = []
    for f in FILES:
        url = BASE + f
        try:
            df = fetch_file(url)
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            continue
        frames.append(df)

    if not frames:
        raise SystemExit("No data fetched. Check network or URLs.")

    data = pd.concat(frames, ignore_index=True)

    # Convert target into binary: 0 -> 0, >0 -> 1
    data = data.dropna(subset=["num"]).reset_index(drop=True)
    data["target"] = (data["num"] > 0).astype(int)
    data = data.drop(columns=["num"])

    # Basic cleaning: fill ca and thal missing with mode
    for c in ["ca", "thal"]:
        if c in data.columns:
            if data[c].isna().any():
                data[c] = data[c].fillna(data[c].mode().iloc[0])

    out_path = os.path.join(DATA_DIR, "heart_disease_combined.csv")
    data.to_csv(out_path, index=False)
    print(f"Saved combined dataset to {out_path}")
    print(f"Dataset shape: {data.shape}")
    print(data["target"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
