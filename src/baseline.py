"""Model baseline untuk klasifikasi sentimen (positive / negative) dari TEKS ulasan saja.

Aturan penting:
- Fitur hanya kolom `review`. JANGAN pakai `customer_rating` atau `emotion` sebagai fitur:
  di PRDECT-ID, bintang 1-2 selalu negatif dan bintang 4-5 hampir selalu positif, jadi rating
  "membocorkan" jawabannya (data leakage). Model jadi terlihat hebat tapi tidak belajar dari teks.
- Pilih model dan atur hyperparameter memakai data `val`. Data `test` hanya dipakai sekali
  di akhir, untuk model final yang sudah dipilih.

Isi:
- majority_baseline(): model yang selalu menebak kelas terbanyak. Batas bawah.
- tfidf_models(): TF-IDF + Logistic Regression, Linear SVM, dan Multinomial Naive Bayes,
  masing-masing dengan fitur kata dan karakter n-gram.

Cara memilih (diputuskan sebelum melihat hasil):
1. Hyperparameter (C atau alpha) dipilih dengan cross-validation 5 fold di train, dibagi per
   produk seperti split utama. Alasannya, val hanya 530 ulasan: memilih banyak nilai
   hyperparameter dengan val membuat pilihan itu ikut "menghafal" val.
2. Keenam kombinasi model x fitur dibandingkan di val. Yang terbaik diuji lagi dengan tiga
   cara membersihkan teks: tanpa pembersihan (raw), clean_text() (clean), dan clean_text() +
   normalisasi kata gaul (slang).
3. Model dengan macro F1 val tertinggi dipilih. Selisihnya dengan model lain diuji dengan
   bootstrap berpasangan; kalau selangnya memuat 0, selisih itu ditulis sebagai "tidak berarti".

Output:
- reports/metrics.csv              satu baris per model (val)
- reports/tfidf_comparison.csv     hyperparameter terpilih, skor CV, skor val, selisih vs terbaik
- reports/predictions_tfidf_val.csv  prediksi model terbaik di val (untuk analisis kesalahan)
- reports/model_costs.csv          ukuran model dan waktu prediksi per ulasan
- models/sentiment_tfidf.joblib    model terbaik (dilatih di train), dipakai aplikasi

Jalankan dari root proyek:  python -m src.baseline
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.evaluate import bootstrap_macro_f1_diff, evaluate, save_metrics
from src.split import load_splits
from src.text import clean_text, normalize_slang

TARGET = "sentiment"
BEST_MODEL_FILE = MODELS_DIR / "sentiment_tfidf.joblib"
COMPARISON_FILE = REPORTS_DIR / "tfidf_comparison.csv"
PREDICTIONS_FILE = REPORTS_DIR / "predictions_tfidf_val.csv"
COSTS_FILE = REPORTS_DIR / "model_costs.csv"

FEATURES = {
    # token_pattern menyimpan kata 1 huruf ("g" untuk "gak"); bawaan sklearn membuangnya.
    "word": dict(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2, sublinear_tf=True),
    # char_wb: potongan 2-5 huruf di dalam batas kata. Tahan terhadap salah ketik dan singkatan.
    "char": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
}
CLASSIFIERS = {
    "logreg": (LogisticRegression(max_iter=5000), {"clf__C": [0.3, 1, 3, 10, 30, 100, 300]}),
    "linear_svm": (LinearSVC(random_state=RANDOM_STATE), {"clf__C": [0.03, 0.1, 0.3, 1, 3]}),
    "naive_bayes": (MultinomialNB(), {"clf__alpha": [0.03, 0.1, 0.3, 1]}),
}
PREPROCESSORS = {"raw": None, "clean": clean_text, "slang": normalize_slang}


def majority_baseline(train, evaluate_on) -> dict:
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train[["review"]], train[TARGET])
    pred = model.predict(evaluate_on[["review"]])
    return evaluate(evaluate_on[TARGET], pred, model="majority", split=evaluate_on["split"].iloc[0])


def fit_tfidf(train, features: str, classifier: str, preprocessing: str) -> GridSearchCV:
    """Pilih hyperparameter dengan CV 5 fold di train (dibagi per produk), lalu latih ulang di seluruh train."""
    clf, grid = CLASSIFIERS[classifier]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=PREPROCESSORS[preprocessing], **FEATURES[features])),
        ("clf", clf),
    ])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    search.fit(train["review"], train[TARGET], groups=train["product_name"])
    return search


def tfidf_models(train, val) -> tuple[list[dict], dict]:
    """Latih dan bandingkan semua kombinasi di val. Kembalikan baris metrik dan info model terbaik."""
    results = {}

    def run(features: str, classifier: str, preprocessing: str) -> None:
        name = f"tfidf_{features}_{classifier}" + ("" if preprocessing == "clean" else f"_{preprocessing}")
        search = fit_tfidf(train, features, classifier, preprocessing)
        pred = search.predict(val["review"])
        row = evaluate(val[TARGET], pred, model=name, split="val")
        results[name] = {
            "row": row,
            "pred": pred,
            "search": search,
            "info": {
                "model": name,
                "features": features,
                "classifier": classifier,
                "preprocessing": preprocessing,
                "best_params": str(search.best_params_),
                "cv_macro_f1": round(search.best_score_, 4),
                "cv_std": round(search.cv_results_["std_test_score"][search.best_index_], 4),
            },
        }

    for features in FEATURES:
        for classifier in CLASSIFIERS:
            run(features, classifier, "clean")

    best_main = max(results.values(), key=lambda r: r["row"]["macro_f1"])["info"]
    for preprocessing in ("raw", "slang"):
        run(best_main["features"], best_main["classifier"], preprocessing)

    best_name = max(results, key=lambda name: results[name]["row"]["macro_f1"])
    best = results[best_name]
    table = []
    for name, r in results.items():
        diff, low, high = bootstrap_macro_f1_diff(val[TARGET], best["pred"], r["pred"])
        table.append({
            **r["info"],
            "val_macro_f1": r["row"]["macro_f1"],
            "val_ci_low": r["row"]["macro_f1_ci_low"],
            "val_ci_high": r["row"]["macro_f1_ci_high"],
            "best_minus_this": round(diff, 4),
            "diff_ci_low": round(low, 4),
            "diff_ci_high": round(high, 4),
            "clearly_worse": bool(low > 0),
        })
    table = pd.DataFrame(table).sort_values("val_macro_f1", ascending=False)
    table.to_csv(COMPARISON_FILE, index=False)
    print(f"\nTersimpan: {COMPARISON_FILE}")
    print(table[["model", "best_params", "cv_macro_f1", "val_macro_f1", "best_minus_this",
                 "diff_ci_low", "diff_ci_high", "clearly_worse"]].to_string(index=False))

    pd.DataFrame({"review_id": val["review_id"], "split": "val", "pred": best["pred"]}).to_csv(
        PREDICTIONS_FILE, index=False
    )
    print(f"Tersimpan: {PREDICTIONS_FILE}")
    return [r["row"] for r in results.values()], {"name": best_name, **best}


def measure_cost(name: str, search: GridSearchCV, train, val) -> dict:
    """Simpan model terbaik dan ukur biayanya: lama latih, ukuran file, waktu prediksi satu ulasan."""
    model = search.best_estimator_
    start = time.perf_counter()
    model.fit(train["review"], train[TARGET])
    fit_seconds = time.perf_counter() - start

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, BEST_MODEL_FILE)

    texts = val["review"].head(200).tolist()
    for text in texts[:5]:
        model.predict([text])
    latencies = []
    for text in texts:
        start = time.perf_counter()
        model.predict([text])
        latencies.append((time.perf_counter() - start) * 1000)
    cost = {
        "model": name,
        "model_mb": round(BEST_MODEL_FILE.stat().st_size / 1e6, 2),
        "fit_seconds": round(fit_seconds, 2),
        "predict_ms_per_review": round(float(np.median(latencies)), 2),
        "hardware": "laptop CPU",
    }
    costs = pd.read_csv(COSTS_FILE) if COSTS_FILE.exists() else pd.DataFrame()
    if not costs.empty:
        costs = costs[costs["model"] != name]
    pd.concat([costs, pd.DataFrame([cost])], ignore_index=True).to_csv(COSTS_FILE, index=False)
    print(f"Tersimpan: {BEST_MODEL_FILE} | {COSTS_FILE}: {cost}")
    return cost


def main() -> None:
    df = load_splits()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    rows = [majority_baseline(train, val)]
    tfidf_rows, best = tfidf_models(train, val)
    rows += tfidf_rows
    save_metrics(rows)
    measure_cost(best["name"], best["search"], train, val)


if __name__ == "__main__":
    main()
