"""Bagi data jadi train / val / test sekali saja, lalu simpan ke data/splits/splits.csv.

Dua aturan pembagian:
1. Per produk (grouped): semua ulasan dari satu produk masuk ke bagian yang sama. Kalau tidak,
   model bisa "menghafal" kata khas produk tertentu dan nilainya di data uji terlihat lebih bagus
   dari kenyataan.
2. Berstrata menurut emotion (5 kelas), yang sekaligus menjaga proporsi sentimen.

Hasil: kira-kira 70% train, 10% val, 20% test. File splits.csv di-commit ke Git supaya pembagian
yang sama dipakai di laptop, Kaggle, dan Colab. JANGAN dibuat ulang setelah eksperimen dimulai.

Jalankan dari root proyek:  python -m src.split
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DATA_SPLITS, RANDOM_STATE, SPLITS_FILE
from src.data import load_clean


def make_splits(df: pd.DataFrame) -> pd.Series:
    split = pd.Series("train", index=df.index, name="split")

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rest_idx, test_idx = next(outer.split(df, df["emotion"], groups=df["product_name"]))
    split.iloc[test_idx] = "test"

    rest = df.iloc[rest_idx]
    inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=RANDOM_STATE)
    _, val_pos = next(inner.split(rest, rest["emotion"], groups=rest["product_name"]))
    split.iloc[rest_idx[val_pos]] = "val"
    return split


def load_splits() -> pd.DataFrame:
    """Data bersih + kolom split. Pakai fungsi ini di semua eksperimen."""
    df = load_clean()
    splits = pd.read_csv(SPLITS_FILE)
    merged = df.merge(splits, on="review_id", how="inner", validate="one_to_one")
    if len(merged) != len(df):
        raise ValueError("splits.csv tidak cocok dengan data bersih. Jangan buat ulang split; periksa data.")
    return merged


def main() -> None:
    if SPLITS_FILE.exists():
        print(f"{SPLITS_FILE} sudah ada. Tidak dibuat ulang (hapus manual kalau memang sengaja).")
        return
    df = load_clean()
    df["split"] = make_splits(df)

    leaked = df.groupby("product_name")["split"].nunique().gt(1).sum()
    assert leaked == 0, "ada produk yang muncul di lebih dari satu bagian"

    DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    df[["review_id", "split"]].to_csv(SPLITS_FILE, index=False)
    print(f"Tersimpan: {SPLITS_FILE}")
    print(pd.crosstab(df["split"], df["sentiment"], margins=True).to_string())


if __name__ == "__main__":
    main()
