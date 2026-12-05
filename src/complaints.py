"""Penanda jenis keluhan (complaint tagger) untuk ulasan negatif, dan ringkasan per kategori (Minggu 3).

Alur:
1. Label keluhan 520 ulasan negatif ada di data/labels/to_label.csv (lihat src/label_sample.py).
   Atas keputusan Faiz, label dibuat oleh AI, bukan manusia; 100 ulasan dilabel ulang secara
   independen (data/labels/check_labels.csv) untuk mengukur konsistensinya (label_agreement).
2. Label dibagi dua per produk (kolom tagger_split): `build` untuk membangun tagger, `test` untuk
   mengukurnya. Dua pendekatan dibandingkan:
   a. Aturan kata kunci (KEYWORDS): mudah dijelaskan, cepat. Hanya boleh dirancang dari `build`.
   b. TF-IDF multi-label (satu regresi logistik biner per jenis keluhan).
3. ATURAN PEMILIHAN (ditetapkan sebelum melihat hasil): tagger dengan micro-F1 tertinggi di
   porsi `test` dipilih; kalau sama, aturan kata kunci menang karena lebih sederhana. Catatan
   jujur: memilih dari 2 kandidat memakai data uji yang sama membuat angka pemenang sedikit
   optimistis.
4. Tagger terpilih dipakai untuk semua ulasan negatif, lalu porsi tiap jenis keluhan per
   kategori dihitung dengan selang kepercayaan Wilson (tiap kategori hanya sekitar 100-120
   ulasan negatif, jadi angkanya tidak boleh ditampilkan seolah pasti).

Aturan umum: ulasan tanpa aspek terdeteksi diisi `vague=1`. Aspek dengan kurang dari
MIN_POSITIVES contoh positif di data latih tidak dipelajari TF-IDF dan selalu diprediksi 0 (daftar
aspek itu dicetak saat latihan).

Jalankan dari root proyek:  python -m src.complaints
"""
from __future__ import annotations

import json
import math
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src.config import DATA_LABELS, MODELS_DIR, REPORTS_DIR
from src.label_sample import ASPECTS
from src.split import load_splits
from src.text import normalize_slang

LABELS_FILE = DATA_LABELS / "to_label.csv"
CHECK_LABELS_FILE = DATA_LABELS / "check_labels.csv"
TAGGER_FILE = MODELS_DIR / "complaint_tagger.joblib"
CHOICE_FILE = REPORTS_DIR / "tagger_choice.json"
EVAL_FILE = REPORTS_DIR / "tagger_eval.csv"
AGREEMENT_FILE = REPORTS_DIR / "label_agreement.csv"
TAGGED_FILE = REPORTS_DIR / "complaints_tagged.csv"
SHARES_FILE = REPORTS_DIR / "complaint_shares.csv"
PREVALENCE_FILE = REPORTS_DIR / "tagger_prevalence.csv"

ALL_CATEGORIES = "Semua kategori"
C_GRID = [0.3, 1, 3, 10, 30]
MIN_POSITIVES = 5
THRESHOLD = 0.5
CV_FOLDS = 5

# Aturan kata kunci per aspek (regex), dicocokkan pada teks hasil normalize_slang dengan batas kata.
# Dirancang HANYA dari porsi `build` (364 ulasan); porsi `test` tidak dilihat. Pola sengaja memuat
# bentuk keluhan ("packing" + "kurang"), supaya pujian di ulasan campuran tidak ikut terhitung.
# Aspek `vague` tidak punya pola: ia otomatis menjadi cadangan kalau tidak ada aspek lain yang cocok.
# Micro-F1 di porsi build (364 ulasan, setelah beberapa putaran perbaikan di porsi yang sama, jadi
# optimistis): 0,766 (precision 0,775; recall 0,758; macro-F1 0,747). Dibekukan sebelum porsi test dinilai.
_PUNCT = re.compile(r"[^\w\s]")
_G1 = r"(?:\w+ ){0,1}"
_G2 = r"(?:\w+ ){0,2}"
_G3 = r"(?:\w+ ){0,3}"
_G5 = r"(?:\w+ ){0,5}"
_USE = r"(?:dipakai|dipake|pakai|pemakaian|dicoba|dipasang|dicuci)"
_BREAK = r"(?:rusak|robek|sobek|mati|patah|putus|mampet|habis|luntur|lepas)"
_LATE_BREAK = (
    r"(?:(?:baru|bru) " + _G3 + _USE + " " + _G3 + _BREAK + r"|"
    r"(?:baru|bru) \w+ (?:hari|minggu|bulan) " + _G2 + _BREAK + r"|"
    r"(?:sehari|seminggu|sebulan|beberapa (?:hari|minggu|bulan)|\d+ (?:hari|minggu|bulan)) " + _G3 + _BREAK + r"|"
    r"(?:setelah|sudah) \w+ (?:hari|minggu|bulan) " + _G3 + _BREAK + r"|"
    r"langsung " + _G1 + _BREAK + r")"
)
KEYWORDS: dict[str, list[str]] = {
    "damaged": [
        r"(?:ke)?rusak(?:an)?",
        r"pecah|retak|penyok\w*|bengkok|kempes|kempot|cacat|lecet\w*|baret\w*|bocor\w*|sobek|robek|lecek|kusut|error|macet|hancur|berlubang|kotor",
        r"tidak " + _G1 + r"(?:berfungsi|fungsi|menyala|nyalah?|hidup|bunyi|tampil|terbaca|konek|charging|ngecas)",
        r"(?:tidak bisa|gabisa|tidak dapat) " + _G2 + r"(?:di ?pakai|di ?gunakan|di ?pake|jalan|ditutup|nutup|dinyalakan|menutup)",
        r"barang " + _G1 + r"kotor|mati",
    ],
    "wrong_item": [
        r"salah (?:kirim|warna|ukuran|barang|produk|varian|size|tipe|pengiriman|ngirim)",
        r"(?:tidak|kurang) sesuai " + r"(?:\w+ ){0,4}(?:pesanan|permintaan|konfirmasi|request)",
        r"(?:yang|barang) salah",
        r"(?:pesan|pesen|pesannya|minta|order|request|direquest|dipesan)\w* (?:\w+ ){0,7}?(?:malah|padahal|eh|kok|yang (?:dikirim|datang|dtg|sampai)|dikirim|di kirim|dikasih|diksh|datengnya|datangnya|dapet|datang|dtg)",
        r"(?:dipesan|dipesen|direquest|diminta) " + _G3 + r"(?:beda|berbeda|lain)",
        r"tanpa (?:konfirmasi|persetujuan)|tidak (?:ada )?konfirmasi",
        r"(?:beda|berbeda) " + _G3 + r"(?:pesanan|dipesan|permintaan)",
    ],
    "not_as_described": [
        r"(?:tidak|kurang|bukan) sesuai(?! (?:dengan )?(?:pesanan|permintaan|konfirmasi|request))",
        r"(?:berbeda|beda) " + _G5 + r"(?:deskripsi|diskripsi|gambar|foto|iklan|posting|dijual|diinfokan)",
        r"(?:tidak|bukan) " + _G1 + r"(?:seampuh|sebesar|seperti) " + _G1 + r"(?:iklan\w*|klaim|gambar|deskripsi|yang di)",
        r"(?:seperti|sprti|spt) " + _G1 + r"(?:iklan\w*|deskripsi|diskripsi|gambar)",
        r"(?:di|dalam) (?:deskripsi|diskripsi|gambar|iklan|foto|keterangan)\w* " + _G5 + r"(?:tapi|namun|ternyata|padahal)",
        r"bukan " + _G1 + r"(?:original|asli|foto asli)",
        r"kekecilan|kebesaran|terlalu (?:kecil|besar)|ukuran\w* " + _G2 + r"(?:kecil|besar|beda)",
        r"promo\w* " + _G3 + r"(?:tidak jelas|kurang jelas)",
    ],
    "poor_quality": [
        r"(?:kualitas\w*|bahan\w*|cetakan|jahitan\w*|material|aroma\w*|wangi\w*|bau\w*|rasa\w*) " + _G3 + r"(?:jelek|buruk|kurang|rendah|tipis|kasar|murahan|tidak bagus|tidak enak|payah|amburadul|cemen|tidak kuat|tidak rapi\w*|amis|aneh|tidak jelas|biasa saja|tidak seperti|asin|hambar)",
        r"(?:jelek|buruk|murahan|rendah) " + _G1 + r"(?:kualitas|bahan)\w*",
        r"tipis|tertipis|murah|kopian|kasar|kusam|pudar|lembek|luntur|berbulu|terkelupas|doyong|longgar",
        r"tidak (?:enak|jelas|sedap) " + _G1 + r"(?:aroma|wangi|bau|rasa)\w*",
        r"(?:aroma|wangi|bau|rasa)\w* " + _G3 + r"(?:tidak|kurang|biasa|amis|ikan)",
        r"(?:mudah|gampang|cepat|rentan) " + _G1 + r"(?:rusak|patah|sobek|robek|copot|lepas|penyok|habis|rontok)",
        _LATE_BREAK,
        r"(?:sekali|dua kali|\d+ ?kali|\d+x) " + _G2 + r"(?:rusak|robek|sobek|mati|patah)",
        r"palsu|imitasi|kw|non ori|tidak original|bukan original",
        r"(?:tidak|kurang) " + _G1 + r"(?:tahan lama|awet|kuat|kokoh|tajam|nempel|lengket|pengaruh|efek|seampuh|grip|maksimal|empuk|adem)",
        r"barang " + _G1 + r"(?:jelek|murahan|tidak bagus|kurang bagus)",
    ],
    "incomplete": [
        r"(?:tidak|kurang) lengkap|tidak utuh",
        r"(?:hanya|cuma|doang) (?:dikirim|dapat|dapet|ada|terkirim|datang|dikirimkan|dikasih|sampai) " + _G1 + r"(?:\d+|satu|dua|tiga)",
        r"(?:kirim|dikirim|sampai|yang datang) " + _G1 + r"cuma \d+",
        r"(?:barang|pesanan|isi|paket)\w* " + _G1 + r"kurang(?! (?:bagus|baik|enak|sesuai|rapi|kokoh|adem|jelas|responsif|teliti))",
        r"tidak " + _G1 + r"(?:ada|dapat|dikasih|diberi|dikirim|diberikan) " + _G3 + r"(?:hadiah|bonus|gratis|free|gift|gimmick|mika|stand)\w*",
        r"(?:hadiah|bonus|gimmick)\w* " + _G3 + r"tidak",
        r"tidak ada " + _G2 + r"(?:dalam|dlm|di) paket",
        r"kurang$|\d+ " + _G3 + r"(?:dikirim|dikasih|dapat|dapet) \d+",
        r"kurang \d+|barang -\d",
    ],
    "shipping": [
        r"pengiriman " + _G2 + r"(?:lama|lambat|molor|telat|buruk)",
        r"(?:dikirim|dikirimnya|diproses|sampai|datang|nyampe|diterima|kirimnya|kirim|proses|pengiriman) " + _G3 + r"(?:lama|lambat|molor|telat|berhari|seminggu|berminggu|sebulan|besoknya|keesokan)",
        r"(?:lama|lambat|lelet) " + _G3 + r"(?:dikirim|kirim\w*|diproses|sampai|nyampe|datang|pengiriman|dateng)",
        r"baru " + _G1 + r"(?:dikirim|diterima|diproses|sampai|datang|dateng)",
        r"(?:tidak|tak|belum) " + _G1 + r"(?:dikirim|terkirim|sampai|diterima|datang|sampe|diproses|dikirimkan)",
        r"(?:tidak|belum) " + _G1 + r"langsung (?:di)?proses",
        r"hilang|molor|telat",
        r"resi " + _G2 + r"(?:invalid|kosong|tidak|nyangkut)",
        r"(?:dikirim|dikirimnya) " + _G2 + r"(?:berikutnya|besok|keesokan)",
    ],
    "packaging": [
        r"(?:packing|packaging|kemasan|pengemasan|pengepakan|bungkus\w*|dikemas|dibungkus|paking)\w* " + _G3 + r"(?:kurang|tidak|jelek|asal|seadanya|tipis|berantakan|rusak|penyok|robek|hanya|cuma|doang|kusut|lecek|buruk|kacau|terkesan|std|standar)",
        r"(?:kurang|tidak|jelek|asal|buruk|kacau|seadanya|berantakan) " + _G2 + r"(?:packing|packaging|kemasan|pengemasan|bungkus\w*|paking)\w*",
        r"tidak " + _G1 + r"(?:ada )?" + _G2 + r"(?:bubble|buble|bubblewrap|bubblewarp|kardus|dus|packing|wrap|wraping|pelindung|pengaman\w*)\w*",
        r"(?:kardus|dus|kotak|box|bungkusan|bungkusnya) " + _G1 + r"(?:rusak|penyok|robek|sobek|kusut|dibuka|kebuka|bekas)",
        r"(?:hanya|cuma|doang|selembar) " + _G3 + r"(?:bubble|buble|plastik|kresek|koran)",
        r"(?:bubble|buble)\w* " + _G3 + r"(?:tapi|tetap|padahal)",
        r"(?:tapi|tetap|padahal) " + _G2 + r"(?:bubble|buble)\w*",
    ],
    "seller_service": [
        r"(?:tidak|belum) " + _G1 + r"(?:dibalas|direspon|direspons|merespon|responsif|ditanggapi|menanggapi|dijawab|ada respon|ada reaksi|membalas)",
        r"(?:respon|respons|tanggapan|pelayanan|layanan)\w* " + _G3 + r"(?:lambat|lama|buruk|jelek|kurang|cuek|jutek|tidak|payah|kacau|mengecewakan|slow)",
        r"slow ?respon\w*|slow response",
        r"(?:lambat|lama|kurang|buruk|cuek|slow|jelek|tidak) " + _G2 + r"(?:respon|respons|pelayanan|menanggapi|menjawab|ditanggapi)\w*",
        r"tidak " + _G1 + r"(?:mau )?(?:bertanggung jawab|tanggung jawab|peduli|kooperatif|amanah|ada solusi|ada itikad|ada yang bertanggung)",
        r"sombong|jutek|cuek|tidak sopan|ngajak ribut|tidak profesional|berbelit|tidak ramah|ngajak debat",
        r"(?:tukar|ditukar|tuker|retur|diretur|refund|return|pengembalian dana|ganti)\w* " + _G3 + r"(?:tidak boleh|tidak bisa|ditolak|susah|mahal|ribet|dipersulit|tidak ada|tidak masuk)",
        r"disuruh " + _G3 + r"(?:kirim balik|balikin|balikkin|nunggu|sabar|menunggu|balik)",
        r"(?:seller|penjual|toko|admin|cs)\w* " + _G3 + r"(?:tidak (?:mau|ada|respon|membalas|menanggapi|amanah|responsif|bertanggung|peduli|kooperatif|meminta|memberi|menginformasikan|jujur)|lambat|slow|cuek|jutek|sombong|menolak)",
        r"(?:komplain|complain|complaint|keluhan)\w* " + _G3 + r"(?:tidak|ditolak|diabaikan|susah|lama|mengecewakan)",
        r"(?:cancel|batal|pembatalan)\w* " + _G3 + r"(?:susah|ribet|tidak bisa|cincong|dipersulit)|cincong",
        r"tanpa (?:konfirmasi|persetujuan|pemberitahuan)|tidak (?:ada )?konfirmasi|no resp\w*|tidak ada respon",
    ],
    "price_value": [
        r"harga\w* " + _G3 + r"(?:mahal|tidak (?:sepadan|sebanding|sesuai|worth)|segitu|segini)",
        r"mahal|kemahalan|overprice|over price|tidak (?:worth|sepadan|sebanding)|rugi|merugikan|boros|buang(?:-buang)? (?:uang|duit)|habisin (?:uang|duit)|uang melayang",
    ],
    "other": [
        r"kadaluarsa|kedaluwarsa|expired|expire\w*|expd|exp",
        r"alergi|gatal|iritasi",
        r"tidak (?:cocok|kompatibel|compatible|konek)",
        r"tidak " + _G1 + r"(?:ada )?(?:instruksi|rincian|petunjuk|panduan|manual)\w*",
        r"selalu gagal",
        r"ios|struk",
    ],
}

# Kalau salah satu pola ini cocok, aspeknya dimatikan. Dipakai untuk membedakan damaged vs
# poor_quality: rusak setelah dipakai atau "mudah rusak" masuk poor_quality, bukan damaged.
KEYWORD_EXCLUDE: dict[str, list[str]] = {
    "damaged": [
        _LATE_BREAK,
        r"(?:mudah|gampang|cepat) " + _G1 + r"(?:rusak|patah|sobek|robek|penyok)",
    ],
    "wrong_item": [r"(?:cuma|hanya) \d+|\d+ ?kg|dikirim " + _G1 + r"(?:besok\w*|keesokan|berikutnya)"],
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Selang kepercayaan 95% (metode Wilson) untuk proporsi k dari n.

    Lebih stabil daripada rumus normal biasa saat n kecil atau proporsinya dekat 0/1,
    yang sering terjadi di sini (sekitar 100 ulasan per kategori).
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _to_binary(frame: pd.DataFrame) -> pd.DataFrame:
    """Kolom aspek (teks '1' atau kosong) jadi int 0/1."""
    out = frame.copy()
    for aspect in ASPECTS:
        out[aspect] = pd.to_numeric(out[aspect], errors="coerce").fillna(0).astype(int)
        if not out[aspect].isin([0, 1]).all():
            raise ValueError(f"Kolom {aspect} hanya boleh berisi 1 atau kosong.")
    return out


def read_aspect_labels(path) -> pd.DataFrame:
    """Baca file label apa adanya (tanpa validasi aturan sampel), aspek jadi int 0/1."""
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return _to_binary(frame)


def load_labels(path=None) -> pd.DataFrame:
    """Label keluhan yang sudah divalidasi, plus product_name dan split dari load_splits().

    Error kalau ada baris tanpa aspek, `vague` bersama aspek lain, atau ulasan yang bukan
    negatif / berasal dari split test.
    """
    labels = read_aspect_labels(path or LABELS_FILE)
    matrix = labels[ASPECTS]

    if (matrix.sum(axis=1) == 0).any():
        bad = labels.loc[matrix.sum(axis=1) == 0, "review_id"].tolist()
        raise ValueError(f"{len(bad)} ulasan belum punya aspek, contoh: {bad[:5]}")
    others = [a for a in ASPECTS if a != "vague"]
    mixed = (labels["vague"] == 1) & (labels[others].sum(axis=1) > 0)
    if mixed.any():
        raise ValueError(f"`vague` tidak boleh bersama aspek lain: {labels.loc[mixed, 'review_id'].tolist()[:5]}")

    info = load_splits()[["review_id", "product_name", "split", "sentiment"]]
    merged = labels.merge(info, on="review_id", how="left", validate="one_to_one")
    if merged["sentiment"].isna().any():
        raise ValueError("Ada review_id label yang tidak ada di data.")
    if (merged["sentiment"] != "negative").any():
        raise ValueError("Ada ulasan non-negatif di file label.")
    if (merged["split"] == "test").any():
        raise ValueError("Ada ulasan split test di file label; split test tidak boleh dipakai untuk melabel.")
    return merged.drop(columns="sentiment")


def label_agreement(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Kesepakatan dua pelabel per aspek pada review_id yang dilabel keduanya.

    Kolom: aspect, n, first_pos, second_pos, both_pos, agreement, cohen_kappa. Baris terakhir
    `exact_match` berisi proporsi ulasan yang seluruh set aspeknya identik. Kappa NaN kalau tidak
    terdefinisi (kedua pelabel hanya memakai satu nilai).
    """
    both = first[["review_id", *ASPECTS]].merge(
        second[["review_id", *ASPECTS]], on="review_id", suffixes=("_1", "_2"), validate="one_to_one"
    )
    rows = []
    for aspect in ASPECTS:
        a, b = both[f"{aspect}_1"], both[f"{aspect}_2"]
        kappa = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else float("nan")
        rows.append(
            {
                "aspect": aspect,
                "n": len(both),
                "first_pos": int(a.sum()),
                "second_pos": int(b.sum()),
                "both_pos": int(((a == 1) & (b == 1)).sum()),
                "agreement": round(float((a == b).mean()), 4),
                "cohen_kappa": round(float(kappa), 4) if not math.isnan(kappa) else float("nan"),
            }
        )
    same = np.all([both[f"{x}_1"].to_numpy() == both[f"{x}_2"].to_numpy() for x in ASPECTS], axis=0)
    rows.append(
        {
            "aspect": "exact_match",
            "n": len(both),
            "first_pos": np.nan,
            "second_pos": np.nan,
            "both_pos": np.nan,
            "agreement": round(float(same.mean()), 4),
            "cohen_kappa": np.nan,
        }
    )
    return pd.DataFrame(rows)


def _with_vague_fallback(matrix: np.ndarray) -> np.ndarray:
    """Baris tanpa aspek apa pun diisi vague=1."""
    matrix = matrix.copy()
    matrix[matrix.sum(axis=1) == 0, ASPECTS.index("vague")] = 1
    return matrix


def keyword_tagger(texts) -> pd.DataFrame:
    """Tagger aturan: cocokkan KEYWORDS (regex, batas kata) pada teks yang dinormalisasi."""
    compiled = {
        aspect: re.compile(r"\b(?:" + "|".join(patterns) + r")\b")
        for aspect, patterns in KEYWORDS.items()
        if patterns
    }
    excluded = {
        aspect: re.compile(r"\b(?:" + "|".join(patterns) + r")\b") for aspect, patterns in KEYWORD_EXCLUDE.items()
    }
    normalized = [" ".join(_PUNCT.sub(" ", normalize_slang(t)).split()) for t in texts]
    matrix = np.zeros((len(normalized), len(ASPECTS)), dtype=int)
    for j, aspect in enumerate(ASPECTS):
        if aspect in compiled:
            matrix[:, j] = [
                int(bool(compiled[aspect].search(t)) and not (aspect in excluded and excluded[aspect].search(t)))
                for t in normalized
            ]
    return pd.DataFrame(_with_vague_fallback(matrix), columns=ASPECTS)


def _fit_pipeline(texts, Y: np.ndarray, C: float) -> dict:
    """Latih satu regresi logistik per aspek yang punya cukup contoh positif."""
    n = len(Y)
    active = [j for j in range(len(ASPECTS)) if MIN_POSITIVES <= Y[:, j].sum() < n]
    pipeline = None
    if active:
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        preprocessor=normalize_slang,
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=5000, C=C)),
                ),
            ]
        )
        pipeline.fit(list(texts), Y[:, active])
    return {"pipeline": pipeline, "active": [ASPECTS[j] for j in active], "C": C}


def tfidf_tag(model: dict, texts) -> pd.DataFrame:
    """Prediksi aspek dengan predict_proba >= THRESHOLD; aspek tidak aktif = 0; kosong -> vague."""
    texts = list(texts)
    matrix = np.zeros((len(texts), len(ASPECTS)), dtype=int)
    if model["pipeline"] is not None and texts:
        proba = model["pipeline"].predict_proba(texts)
        for column, aspect in enumerate(model["active"]):
            matrix[:, ASPECTS.index(aspect)] = (proba[:, column] >= THRESHOLD).astype(int)
    return pd.DataFrame(_with_vague_fallback(matrix), columns=ASPECTS)


def fit_tfidf_tagger(texts, Y, groups, C: float | None = None) -> dict:
    """Latih tagger TF-IDF multi-label dan kembalikan dict model.

    C dipilih dari C_GRID lewat GroupKFold(5) per produk dengan micro-F1 (hasil prediksi
    seluruh lipatan digabung), hanya pada data yang diberikan. Kalau C diberikan, pencarian
    dilewati. Aspek dengan kurang dari MIN_POSITIVES positif di data latih selalu diprediksi 0;
    daftarnya dicetak.
    """
    texts = np.asarray(list(texts), dtype=object)
    Y = np.asarray(Y)
    groups = np.asarray(groups)

    if C is None:
        scores = {}
        for candidate in C_GRID:
            oof = np.zeros_like(Y)
            for train_idx, valid_idx in GroupKFold(n_splits=CV_FOLDS).split(texts, groups=groups):
                fold_model = _fit_pipeline(texts[train_idx], Y[train_idx], candidate)
                oof[valid_idx] = tfidf_tag(fold_model, texts[valid_idx]).to_numpy()
            scores[candidate] = f1_score(Y, oof, average="micro", zero_division=0)
        C = max(scores, key=scores.get)
        print("Micro-F1 CV per C:", {k: round(v, 4) for k, v in scores.items()}, "-> C =", C)

    model = _fit_pipeline(texts, Y, C)
    skipped = [a for a in ASPECTS if a not in model["active"]]
    print(f"Aspek tidak dipelajari (positif < {MIN_POSITIVES}), selalu diprediksi 0: {skipped}")
    return model


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def _ci_columns(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    low, high = wilson_ci(k, n)
    return k / n, low, high


def evaluate_tagger(Y_true, Y_pred, name: str) -> pd.DataFrame:
    """Precision, recall, dan F1 per aspek (CI Wilson untuk precision dan recall).

    Baris `micro` menjumlahkan tp/fp/fn semua aspek; baris `macro` berisi rata-rata F1 per aspek
    yang punya support (aspek tanpa contoh di data uji dilewati).
    """
    true = np.asarray(Y_true)
    pred = np.asarray(Y_pred)

    def row(label: str, tp: int, fp: int, fn: int) -> dict:
        precision, p_low, p_high = _ci_columns(tp, tp + fp)
        recall, r_low, r_high = _ci_columns(tp, tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
        return {
            "tagger": name,
            "aspect": label,
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "precision_ci_low": p_low,
            "precision_ci_high": p_high,
            "recall": recall,
            "recall_ci_low": r_low,
            "recall_ci_high": r_high,
            "f1": f1,
        }

    rows = []
    for j, aspect in enumerate(ASPECTS):
        t, p = true[:, j], pred[:, j]
        rows.append(row(aspect, int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 1)).sum()), int(((t == 1) & (p == 0)).sum())))
    total = pd.DataFrame(rows)
    micro = row("micro", int(total["tp"].sum()), int(total["fp"].sum()), int(total["fn"].sum()))
    macro = {key: float("nan") for key in micro}
    macro.update({"tagger": name, "aspect": "macro", "f1": float(total.loc[total["support"] > 0, "f1"].mean())})
    return pd.concat([total, pd.DataFrame([micro, macro])], ignore_index=True)


def tag_complaints(texts, model: dict | None = None) -> pd.DataFrame:
    """Jenis keluhan untuk daftar teks memakai tagger terpilih (CHOICE_FILE). Dipakai aplikasi."""
    choice = json.loads(CHOICE_FILE.read_text(encoding="utf-8"))
    if choice["best"] == "keyword":
        return keyword_tagger(texts)
    return tfidf_tag(model or joblib.load(TAGGER_FILE), texts)


def share_by_category(tagged: pd.DataFrame) -> pd.DataFrame:
    """Porsi tiap aspek per kategori (dan `Semua kategori`) dengan CI Wilson.

    `tagged` berisi kolom category dan 11 kolom aspek 0/1, satu baris per ulasan negatif.
    """
    groups = [(name, frame) for name, frame in tagged.groupby("category")]
    groups.append((ALL_CATEGORIES, tagged))
    rows = []
    for category, frame in groups:
        n = len(frame)
        for aspect in ASPECTS:
            k = int(frame[aspect].sum())
            low, high = wilson_ci(k, n)
            rows.append(
                {
                    "category": category,
                    "aspect": aspect,
                    "k": k,
                    "n": n,
                    "share": k / n if n else 0.0,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def prevalence_check(
    labels: pd.DataFrame, build_model: dict, shares: pd.DataFrame | None = None, tagger: str = "tfidf"
) -> pd.DataFrame:
    """Bandingkan porsi tiap aspek menurut tagger dengan porsi menurut label.

    Tagger TF-IDF dilatih di build dan memprediksi porsi `test`. Kolom: label_share_test,
    tagger_share_test, ratio_test (tagger/label, NaN kalau label 0), label_share_520 (semua label),
    dan tagger_share_all (porsi `Semua kategori` di `shares`, kalau diberikan). Kolom `tagger`
    memuat nama tagger terpilih untuk angka tagger_share_all.
    """
    test = labels[labels["tagger_split"] == "test"]
    tagger_test = tfidf_tag(build_model, test["review"])
    all_shares = (
        shares[shares["category"] == ALL_CATEGORIES].set_index("aspect")["share"] if shares is not None else None
    )
    rows = []
    for aspect in ASPECTS:
        label_test = float(test[aspect].mean())
        tagger_share = float(tagger_test[aspect].mean())
        rows.append(
            {
                "tagger": tagger,
                "aspect": aspect,
                "label_share_test": label_test,
                "tagger_share_test": tagger_share,
                "ratio_test": tagger_share / label_test if label_test else float("nan"),
                "label_share_520": float(labels[aspect].mean()),
                "tagger_share_all": float(all_shares[aspect]) if all_shares is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    labels = load_labels()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if CHECK_LABELS_FILE.exists():
        agreement = label_agreement(labels, read_aspect_labels(CHECK_LABELS_FILE))
        agreement.to_csv(AGREEMENT_FILE, index=False)
        print(f"Tersimpan: {AGREEMENT_FILE}")
        print(agreement.to_string(index=False))

    build = labels[labels["tagger_split"] == "build"]
    test = labels[labels["tagger_split"] == "test"]
    Y_test = test[ASPECTS].to_numpy()

    keyword_pred = keyword_tagger(test["review"]).to_numpy()
    model = fit_tfidf_tagger(build["review"], build[ASPECTS].to_numpy(), build["product_name"])
    tfidf_pred = tfidf_tag(model, test["review"]).to_numpy()

    evaluation = pd.concat(
        [evaluate_tagger(Y_test, keyword_pred, "keyword"), evaluate_tagger(Y_test, tfidf_pred, "tfidf")],
        ignore_index=True,
    )
    evaluation.to_csv(EVAL_FILE, index=False)
    print(f"Tersimpan: {EVAL_FILE}")

    micro = evaluation[evaluation["aspect"] == "micro"].set_index("tagger")["f1"]
    best = "tfidf" if micro["tfidf"] > micro["keyword"] else "keyword"
    print(f"Micro-F1 test: keyword={micro['keyword']:.4f}, tfidf={micro['tfidf']:.4f} -> terpilih: {best}")

    if best == "tfidf":
        final = fit_tfidf_tagger(labels["review"], labels[ASPECTS].to_numpy(), labels["product_name"], C=model["C"])
        joblib.dump(final, TAGGER_FILE)
        print(f"Tersimpan: {TAGGER_FILE}")
    CHOICE_FILE.write_text(
        json.dumps(
            {
                "best": best,
                "micro_f1_test": {"keyword": round(float(micro["keyword"]), 4), "tfidf": round(float(micro["tfidf"]), 4)},
                "tfidf_C": model["C"],
                "selection_rule": "micro-F1 tertinggi di porsi test; seri -> keyword",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    all_split = load_splits()
    negatives = all_split[all_split["sentiment"] == "negative"]
    predicted = tag_complaints(negatives["review"])
    tagged = pd.concat(
        [negatives[["review_id", "category", "split"]].reset_index(drop=True), predicted], axis=1
    )
    tagged.to_csv(TAGGED_FILE, index=False)
    shares = share_by_category(tagged)
    shares.to_csv(SHARES_FILE, index=False)
    print(f"Tersimpan: {TAGGED_FILE} ({len(tagged)} ulasan) dan {SHARES_FILE}")

    prevalence = prevalence_check(labels, model, shares, tagger=best)
    prevalence.to_csv(PREVALENCE_FILE, index=False)
    print(f"Tersimpan: {PREVALENCE_FILE}")
    print(prevalence.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
