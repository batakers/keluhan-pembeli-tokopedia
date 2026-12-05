"""Baca PRDECT-ID mentah, rapikan nama kolom, buang duplikat, dan simpan ke data/processed/reviews.csv.

Kolom hasil (bahasa Inggris, snake_case):
    review_id        id tetap, dari nomor baris file asli: r0001 ... r5400
    category         kategori produk Tokopedia (29 kategori)
    product_name, location, price, overall_rating, number_sold, total_reviews
    customer_rating  bintang 1-5 dari pembeli
    review           teks ulasan
    sentiment        positive | negative
    emotion          anger | fear | happy | love | sadness

Kebijakan duplikat: ulasan dengan teks persis sama hanya disimpan sekali (yang pertama).
Tujuannya supaya teks yang sama tidak muncul di data latih dan data uji sekaligus.
Label untuk teks kembar selalu sama (diperiksa di validate()).

Jalankan dari root proyek:  python -m src.data
"""
from __future__ import annotations

import pandas as pd

from src.config import CLEAN_FILE, DATA_PROCESSED, RAW_FILE
from src.download import download_raw

COLUMN_MAP = {
    "Category": "category",
    "Product Name": "product_name",
    "Location": "location",
    "Price": "price",
    "Overall Rating": "overall_rating",
    "Number Sold": "number_sold",
    "Total Review": "total_reviews",
    "Customer Rating": "customer_rating",
    "Customer Review": "review",
    "Sentiment": "sentiment",
    "Emotion": "emotion",
}

SENTIMENTS = {"positive", "negative"}
EMOTIONS = {"anger", "fear", "happy", "love", "sadness"}


def load_raw() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"{RAW_FILE} belum ada. Jalankan dulu: python -m src.download")
    df = pd.read_csv(RAW_FILE, encoding="utf-8")
    missing = set(COLUMN_MAP) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom yang diharapkan tidak ada: {sorted(missing)}")
    df = df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]
    df.insert(0, "review_id", [f"r{i:04d}" for i in range(1, len(df) + 1)])
    df["review"] = df["review"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    df["emotion"] = df["emotion"].str.strip().str.lower()
    return df


def validate(df: pd.DataFrame) -> None:
    """Cek asumsi yang dipakai di seluruh proyek. Error kalau ada yang tidak terpenuhi."""
    problems = []
    if df["review_id"].duplicated().any():
        problems.append("review_id tidak unik")
    if df["review"].eq("").any():
        problems.append("ada ulasan kosong")
    bad_sent = set(df["sentiment"]) - SENTIMENTS
    if bad_sent:
        problems.append(f"sentiment tidak dikenal: {sorted(bad_sent)}")
    bad_emo = set(df["emotion"]) - EMOTIONS
    if bad_emo:
        problems.append(f"emotion tidak dikenal: {sorted(bad_emo)}")
    if not df["customer_rating"].between(1, 5).all():
        problems.append("customer_rating di luar 1-5")
    conflicts = df.groupby("review")["sentiment"].nunique().gt(1).sum()
    if conflicts:
        problems.append(f"{conflicts} teks ulasan kembar dengan label sentimen berbeda")
    if problems:
        raise ValueError("Data belum lolos validasi:\n- " + "\n- ".join(problems))


def build() -> pd.DataFrame:
    df = load_raw()
    validate(df)
    before = len(df)
    df = df.drop_duplicates(subset="review", keep="first").reset_index(drop=True)
    print(f"Baris mentah: {before:,} | duplikat teks dibuang: {before - len(df):,} | sisa: {len(df):,}")
    return df


def load_clean() -> pd.DataFrame:
    """Baca data bersih (hasil python -m src.data)."""
    if not CLEAN_FILE.exists():
        raise FileNotFoundError(f"{CLEAN_FILE} belum ada. Jalankan dulu: python -m src.data")
    return pd.read_csv(CLEAN_FILE, encoding="utf-8")


def ensure_clean() -> None:
    """Pastikan data bersih ada; kalau belum, unduh (cek hash) dan bangun. Dipakai aplikasi di hosting."""
    if CLEAN_FILE.exists():
        return
    download_raw()
    main()


def main() -> None:
    df = build()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False, encoding="utf-8")
    print(f"Tersimpan: {CLEAN_FILE}")
    print(df["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()
