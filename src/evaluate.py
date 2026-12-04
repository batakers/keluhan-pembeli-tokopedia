"""Metrik evaluasi yang dipakai semua model, supaya perbandingannya adil.

Metrik utama: macro F1 (rata-rata F1 per kelas). Dipakai karena memberi bobot sama untuk setiap
kelas; akurasi bisa terlihat bagus walau model gagal di kelas yang lebih kecil.
Selang kepercayaan 95% dihitung dengan bootstrap pada data uji, supaya kelihatan apakah selisih
antar-model benar-benar berarti atau hanya kebetulan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import METRICS_FILE, RANDOM_STATE, REPORTS_DIR


def bootstrap_macro_f1(y_true, y_pred, n_boot: int = 1000, seed: int = RANDOM_STATE) -> tuple[float, float]:
    """Selang kepercayaan 95% untuk macro F1 dengan resampling baris data uji."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_macro_f1_diff(
    y_true, pred_a, pred_b, n_boot: int = 1000, seed: int = RANDOM_STATE
) -> tuple[float, float, float]:
    """Selisih macro F1 (a - b) dan selang kepercayaan 95%-nya, dengan bootstrap berpasangan.

    Kedua model dinilai pada sampel bootstrap yang SAMA. Ini lebih tepat daripada melihat apakah
    dua selang kepercayaan terpisah saling tumpang tindih. Kalau selangnya memuat 0, selisihnya
    belum bisa dibedakan dari kebetulan.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(
            f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
            - f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        )
    diff = f1_score(y_true, pred_a, average="macro", zero_division=0) - f1_score(
        y_true, pred_b, average="macro", zero_division=0
    )
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(diff), float(low), float(high)


def evaluate(y_true, y_pred, model: str, split: str, task: str = "sentiment") -> dict:
    """Hitung metrik, cetak laporan per kelas, dan kembalikan satu baris ringkasan."""
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    low, high = bootstrap_macro_f1(y_true, y_pred)
    row = {
        "task": task,
        "model": model,
        "split": split,
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(macro, 4),
        "macro_f1_ci_low": round(low, 4),
        "macro_f1_ci_high": round(high, 4),
    }
    print(f"\n== {task} | {model} | {split} (n={len(y_true)}) ==")
    print(classification_report(y_true, y_pred, digits=3, zero_division=0))
    labels = sorted(set(y_true) | set(y_pred))
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    print("Confusion matrix (baris = label asli, kolom = prediksi):")
    print(cm.to_string())
    return row


def save_metrics(rows: list[dict]) -> None:
    """Simpan ke reports/metrics.csv. Baris dengan task+model+split yang sama ditimpa."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if METRICS_FILE.exists():
        old = pd.read_csv(METRICS_FILE)
        key = ["task", "model", "split"]
        old = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["task", "split", "macro_f1"], ascending=[True, True, False]).to_csv(
        METRICS_FILE, index=False
    )
    print(f"\nTersimpan: {METRICS_FILE}")
