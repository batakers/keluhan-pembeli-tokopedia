"""Prediksi sentimen dengan model TF-IDF tersimpan (models/sentiment_tfidf.joblib).

Dipakai aplikasi Streamlit, dan untuk menulis prediksi test kalau TF-IDF terpilih sebagai model
final (lihat src/select_final.py). Model ini sudah memuat pembersihan teksnya sendiri, jadi
masukannya teks ulasan mentah.

Jalankan dari root proyek:  python -m src.predict --split test
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from src.baseline import BEST_MODEL_FILE
from src.config import REPORTS_DIR
from src.split import load_splits


def load_model(path=BEST_MODEL_FILE):
    return joblib.load(path)


def predict_split(split: str, model=None) -> pd.DataFrame:
    """Prediksi satu split dengan format yang dibaca src/score_predictions.py."""
    model = model or load_model()
    df = load_splits()
    frame = df[df["split"] == split]
    return pd.DataFrame({"review_id": frame["review_id"].to_numpy(), "split": split, "pred": model.predict(frame["review"])})


def main() -> None:
    parser = argparse.ArgumentParser(description="Tulis prediksi model TF-IDF untuk satu split.")
    parser.add_argument("--split", required=True, choices=["val", "test"])
    args = parser.parse_args()
    path = REPORTS_DIR / f"predictions_tfidf_{args.split}.csv"
    predict_split(args.split).to_csv(path, index=False)
    print(f"Tersimpan: {path}")


if __name__ == "__main__":
    main()
