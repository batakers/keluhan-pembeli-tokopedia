"""Buat sampel ulasan negatif untuk diberi label keluhan secara manual (Minggu 3).

Output: data/labels/to_label.csv, satu baris per ulasan, dengan satu kolom kosong untuk setiap
jenis keluhan di docs/TAKSONOMI-KELUHAN.md. Isi dengan 1 (ada) atau biarkan kosong (tidak ada).
Satu ulasan boleh punya lebih dari satu jenis keluhan.

Sampel diambil merata per kategori produk, supaya kategori kecil tetap terwakili.
Sampel diambil dari split train dan val saja; ulasan test disisihkan untuk pengujian akhir
tagger keluhan juga (lihat docs/RENCANA.md Minggu 3).

PENTING: label di folder ini harus dibuat oleh Faiz sendiri, bukan oleh AI. Label inilah yang
dipakai untuk mengukur seberapa benar tagger keluhan; kalau labelnya dibuat model, pengukurannya
tidak berarti.

Jalankan dari root proyek:  python -m src.label_sample
"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_LABELS, RANDOM_STATE
from src.split import load_splits

OUTPUT_FILE = DATA_LABELS / "to_label.csv"

# Harus sama dengan kunci di docs/TAKSONOMI-KELUHAN.md. Perbarui keduanya bersamaan.
ASPECTS = [
    "damaged",
    "wrong_item",
    "not_as_described",
    "poor_quality",
    "incomplete",
    "shipping",
    "packaging",
    "seller_service",
    "price_value",
    "vague",
    "other",
]

PER_CATEGORY = 20  # 26 kategori x 20 = sekitar 520 ulasan


def main() -> None:
    if OUTPUT_FILE.exists():
        print(f"{OUTPUT_FILE} sudah ada. Tidak ditimpa supaya label yang sudah diisi tidak hilang.")
        return

    df = load_splits()
    pool = df[(df["sentiment"] == "negative") & (df["split"] != "test")]
    # Acak dulu, ambil maksimal PER_CATEGORY per kategori, lalu acak lagi urutannya
    # supaya proses melabel tidak berurutan per kategori.
    sample = (
        pool.sample(frac=1, random_state=RANDOM_STATE)
        .groupby("category")
        .head(PER_CATEGORY)
        .sample(frac=1, random_state=RANDOM_STATE)
    )
    out = sample[["review_id", "category", "review"]].copy()
    for aspect in ASPECTS:
        out[aspect] = ""
    out["note"] = ""

    DATA_LABELS.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")  # utf-8-sig supaya rapi dibuka di Excel
    print(f"Tersimpan: {OUTPUT_FILE} ({len(out)} ulasan dari {out['category'].nunique()} kategori)")


if __name__ == "__main__":
    main()
