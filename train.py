"""
Model training pipeline for SMS/Email spam detection.

Dataset: UCI SMS Spam Collection
  - 5,572 messages labelled ham (0) or spam (1)
  - Downloaded automatically on first run via sklearn's fetch_openml or a
    bundled CSV if available.

Run:
    python train.py
"""

import os
import pickle
import urllib.request

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import download_nltk_resources, transform_text

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "spam.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

# UCI SMS Spam Collection (hosted on raw GitHub mirror)
DATASET_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)

# Fallback: Kaggle-style CSV with header v1,v2
DATASET_URL_CSV = (
    "https://raw.githubusercontent.com/mohitgupta-omg/"
    "Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["target", "text"])
    df["target"] = df["target"].map({"ham": 0, "spam": 1})
    return df


def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    df = df[["v1", "v2"]].rename(columns={"v1": "target", "v2": "text"})
    df["target"] = df["target"].map({"ham": 0, "spam": 1})
    return df


def download_dataset():
    """Download dataset if not present locally."""
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    if os.path.exists(DATA_PATH):
        return

    print("[INFO] Dataset not found. Downloading …")
    try:
        urllib.request.urlretrieve(DATASET_URL_CSV, DATA_PATH)
        print("[INFO] Dataset downloaded successfully.")
    except Exception as e:
        raise RuntimeError(
            f"Could not download dataset: {e}\n"
            "Please manually place spam.csv in the data/ directory."
        )


def load_data() -> pd.DataFrame:
    download_dataset()
    try:
        return _load_csv(DATA_PATH)
    except Exception:
        return _load_tsv(DATA_PATH)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().dropna(subset=["target", "text"])
    df["target"] = df["target"].astype(int)

    print(f"[INFO] Dataset shape after cleaning: {df.shape}")
    print(f"[INFO] Class distribution:\n{df['target'].value_counts()}")

    # Text features
    df["num_characters"] = df["text"].apply(len)
    df["num_words"] = df["text"].apply(lambda x: len(x.split()))
    df["processed"] = df["text"].apply(transform_text)
    return df


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(df: pd.DataFrame):
    X = df["processed"]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000)),
        ("clf", MultinomialNB()),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report": classification_report(y_test, y_pred, target_names=["Ham", "Spam"]),
    }

    print("\n===== Evaluation =====")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(metrics["report"])

    return pipeline, metrics


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_artifacts(pipeline, metrics, df):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    # Save full pipeline (vectorizer + model)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    # Save dataset stats for the dashboard
    stats = {
        "total": len(df),
        "ham": int((df["target"] == 0).sum()),
        "spam": int((df["target"] == 1).sum()),
        "metrics": metrics,
    }
    stats_path = os.path.join(BASE_DIR, "models", "stats.pkl")
    with open(stats_path, "wb") as f:
        pickle.dump(stats, f)

    print(f"\n[INFO] Model saved to: {MODEL_PATH}")


def load_pipeline():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    download_nltk_resources()
    df = load_data()
    df = preprocess_data(df)
    pipeline, metrics = train(df)
    save_artifacts(pipeline, metrics, df)
    print("\n[INFO] Training complete. Run `streamlit run app.py` to launch the app.")
