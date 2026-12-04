"""Nilai file prediksi (mis. dari src/train_indobert.py di Kaggle) di laptop dengan src/evaluate.py,
supaya metriknya dihitung dengan cara yang sama persis dengan baseline.

Jalankan dari root proyek:
  python -m src.score_predictions reports/predictions_indobert_val.csv --model indobert
Split `test` hanya boleh dinilai sekali untuk model final (tambahkan --final).
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.evaluate import evaluate, save_metrics
from src.split import load_splits


def score_file(path, model: str, final: bool = False) -> dict:
    """Baca file prediksi, cocokkan dengan label asli, lalu hitung metrik lewat evaluate()."""
    preds = pd.read_csv(path)
    splits_in_file = preds["split"].unique()
    if len(splits_in_file) != 1:
        raise ValueError(f"File harus berisi tepat satu split, ditemukan: {list(splits_in_file)}")
    split = str(splits_in_file[0])
    if split == "test" and not final:
        raise ValueError(
            "Split test hanya dinilai sekali untuk model final (lihat CLAUDE.md). "
            "Jalankan dengan --final kalau memang model final."
        )

    truth = load_splits()
    truth = truth[truth["split"] == split]
    if len(preds) != len(truth):
        raise ValueError(f"Jumlah baris {len(preds)} != jumlah baris split {split} ({len(truth)}).")

    merged = truth[["review_id", "sentiment"]].merge(
        preds[["review_id", "pred"]], on="review_id", how="inner", validate="one_to_one"
    )
    if len(merged) != len(truth):
        raise ValueError(f"Hanya {len(merged)} dari {len(truth)} review_id split {split} ada di file prediksi.")

    return evaluate(merged["sentiment"], merged["pred"], model=model, split=split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nilai file prediksi sentimen.")
    parser.add_argument("path")
    parser.add_argument("--model", required=True)
    parser.add_argument("--final", action="store_true", help="izinkan menilai split test")
    args = parser.parse_args()
    row = score_file(args.path, model=args.model, final=args.final)
    save_metrics([row])


if __name__ == "__main__":
    main()
