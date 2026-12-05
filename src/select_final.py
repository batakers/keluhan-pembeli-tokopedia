"""Pilih model sentimen final memakai val saja, dengan aturan yang ditulis SEBELUM skor IndoBERT
dilihat (docs/RENCANA.md, Minggu 2):

1. Run IndoBERT terbaik = macro F1 val tertinggi di antara reports/predictions_indobert_lr*_val.csv.
2. Run itu dibandingkan dengan TF-IDF terbaik (reports/predictions_tfidf_val.csv) memakai bootstrap
   berpasangan: selisih macro F1 IndoBERT - TF-IDF pada sampel ulang yang sama.
3. IndoBERT jadi model final hanya kalau batas bawah selang selisihnya > 0. Kalau tidak, TF-IDF
   dipilih karena jauh lebih kecil dan cepat.

Skrip ini tidak menyentuh test. Setelah model final dipilih, test dinilai SATU kali:
  python -m src.score_predictions reports/predictions_<final>_test.csv --model <final> --final

Jalankan dari root proyek:  python -m src.select_final
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import f1_score

from src.config import REPORTS_DIR
from src.evaluate import bootstrap_macro_f1_diff
from src.split import load_splits

TFIDF_NAME = "tfidf_char_logreg_slang"
TFIDF_VAL_FILE = REPORTS_DIR / "predictions_tfidf_val.csv"
SELECTION_FILE = REPORTS_DIR / "final_selection.json"


def load_val_predictions(path, truth: pd.DataFrame) -> pd.Series:
    """Prediksi yang diurutkan sama dengan `truth`, supaya bootstrap berpasangan memakai baris yang sama."""
    preds = pd.read_csv(path)
    if set(preds["split"]) != {"val"}:
        raise ValueError(f"{path} harus berisi split val saja.")
    merged = truth.merge(preds[["review_id", "pred"]], on="review_id", how="left", validate="one_to_one")
    if merged["pred"].isna().any() or len(preds) != len(truth):
        raise ValueError(f"{path} tidak memuat tepat semua {len(truth)} review_id val.")
    return merged["pred"]


def main() -> None:
    df = load_splits()
    truth = df.loc[df["split"] == "val", ["review_id", "sentiment"]].reset_index(drop=True)
    y_true = truth["sentiment"]

    tfidf = load_val_predictions(TFIDF_VAL_FILE, truth)
    runs = {
        path.name.removeprefix("predictions_").removesuffix("_val.csv"): load_val_predictions(path, truth)
        for path in sorted(REPORTS_DIR.glob("predictions_indobert_lr*_val.csv"))
    }
    if not runs:
        raise FileNotFoundError("Belum ada reports/predictions_indobert_lr*_val.csv.")

    scores = {name: f1_score(y_true, pred, average="macro") for name, pred in runs.items()}
    best = max(scores, key=scores.get)
    diff, low, high = bootstrap_macro_f1_diff(y_true, runs[best], tfidf)
    final = best if low > 0 else TFIDF_NAME

    result = {
        "rule": "IndoBERT final hanya kalau batas bawah selang bootstrap berpasangan (IndoBERT - TF-IDF) di val > 0",
        "indobert_val_macro_f1": {name: round(score, 4) for name, score in scores.items()},
        "best_indobert": best,
        "tfidf_model": TFIDF_NAME,
        "tfidf_val_macro_f1": round(f1_score(y_true, tfidf, average="macro"), 4),
        "indobert_minus_tfidf": round(diff, 4),
        "diff_ci_low": round(low, 4),
        "diff_ci_high": round(high, 4),
        "final_model": final,
    }
    SELECTION_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Tersimpan: {SELECTION_FILE}")


if __name__ == "__main__":
    main()
