"""Model baseline untuk klasifikasi sentimen (positive / negative) dari TEKS ulasan saja.

Aturan penting:
- Fitur hanya kolom `review`. JANGAN pakai `customer_rating` atau `emotion` sebagai fitur:
  di PRDECT-ID, bintang 1-2 selalu negatif dan bintang 4-5 hampir selalu positif, jadi rating
  "membocorkan" jawabannya (data leakage). Model jadi terlihat hebat tapi tidak belajar dari teks.
- Pilih model dan atur hyperparameter memakai data `val`. Data `test` hanya dipakai sekali
  di akhir, untuk model final yang sudah dipilih.

Status:
- majority_baseline(): sudah jadi, sebagai contoh dan batas bawah (model yang selalu menebak
  kelas terbanyak). Model lain harus mengalahkan angka ini.
- tfidf_models(): TODO Minggu 2 (lihat docs/RENCANA.md).

Jalankan dari root proyek:  python -m src.baseline
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier

from src.evaluate import evaluate, save_metrics
from src.split import load_splits

TARGET = "sentiment"


def majority_baseline(train, evaluate_on) -> dict:
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train[["review"]], train[TARGET])
    pred = model.predict(evaluate_on[["review"]])
    return evaluate(evaluate_on[TARGET], pred, model="majority", split=evaluate_on["split"].iloc[0])


def tfidf_models(train, val) -> list[dict]:
    """TODO Minggu 2: TF-IDF + Logistic Regression, Linear SVM, dan Multinomial Naive Bayes.

    Yang perlu diputuskan (dan dijelaskan di README):
    - Pembersihan teks: huruf kecil, URL, huruf berulang ("mantappp"), angka, emoji.
    - Fitur kata (unigram/bigram) vs karakter n-gram (lebih tahan salah ketik dan singkatan).
    - Normalisasi kata gaul ("gk", "bgt", "sy") perlu atau tidak? Uji dengan data val.
    - Simpan model terbaik ke models/ dengan joblib, untuk dipakai di aplikasi Streamlit.
    """
    raise NotImplementedError("Minggu 2: implementasikan model TF-IDF (lihat docs/RENCANA.md).")


def main() -> None:
    df = load_splits()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    rows = [majority_baseline(train, val)]
    save_metrics(rows)


if __name__ == "__main__":
    main()
