"""Buat sampel ulasan negatif untuk diberi label keluhan (Minggu 3).

Output: data/labels/to_label.csv, satu baris per ulasan, dengan satu kolom kosong untuk setiap
jenis keluhan di docs/TAKSONOMI-KELUHAN.md. Isi dengan 1 (ada) atau biarkan kosong (tidak ada).
Satu ulasan boleh punya lebih dari satu jenis keluhan.

Sampel diambil merata per kategori produk, supaya kategori kecil tetap terwakili, dari split
train dan val saja.

Kolom `tagger_split` membagi sampel ini untuk tagger keluhan: `build` (sekitar 70%, untuk
membangun tagger) dan `test` (sekitar 30%, untuk mengukurnya). Pembagiannya per produk, seperti
split utama, dan dikunci di file ini sebelum melabel.

Juga dibuat data/interim/check_sample.csv: 100 ulasan acak dari porsi build, tanpa label, untuk
pelabel kedua (cek konsistensi). Hasilnya disimpan di data/labels/check_labels.csv.

Siapa yang melabel: atas keputusan Faiz (5 Des 2026), label dibuat oleh AI (Devin), dan dicek
oleh pelabel AI kedua yang tidak melihat label pertama. Jadi angka ketepatan tagger berarti
kecocokan dengan label AI, bukan dengan penilaian manusia. Ini wajib ditulis di README.

Jalankan dari root proyek:  python -m src.label_sample
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import DATA_INTERIM, DATA_LABELS, RANDOM_STATE
from src.split import load_splits

OUTPUT_FILE = DATA_LABELS / "to_label.csv"
CHECK_FILE = DATA_INTERIM / "check_sample.csv"
CHECK_SIZE = 100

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
    build_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE).split(
            sample, groups=sample["product_name"]
        )
    )
    sample = sample.assign(tagger_split="build")
    sample.iloc[test_idx, sample.columns.get_loc("tagger_split")] = "test"

    out = sample[["review_id", "category", "tagger_split", "review"]].copy()
    for aspect in ASPECTS:
        out[aspect] = ""
    out["note"] = ""

    DATA_LABELS.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")  # utf-8-sig supaya rapi dibuka di Excel
    print(f"Tersimpan: {OUTPUT_FILE} ({len(out)} ulasan dari {out['category'].nunique()} kategori)")
    print(out["tagger_split"].value_counts().to_string())

    check = out[out["tagger_split"] == "build"].sample(CHECK_SIZE, random_state=RANDOM_STATE)
    check = check.drop(columns="tagger_split")
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    check.to_csv(CHECK_FILE, index=False, encoding="utf-8-sig")
    print(f"Tersimpan: {CHECK_FILE} ({len(check)} ulasan, kolom label kosong)")


if __name__ == "__main__":
    main()
