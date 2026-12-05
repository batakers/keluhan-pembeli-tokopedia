"""Aplikasi Streamlit: keluhan pembeli Tokopedia per kategori produk.

Tiga halaman:
1. Keluhan per kategori: porsi jenis keluhan per kategori beserta selang kepercayaan dan contoh ulasan.
2. Coba ulasan: tempel satu ulasan, lihat prediksi sentimen dan jenis keluhannya.
3. Tentang model: perbandingan model, ketepatan penanda keluhan, dan keterbatasan data.

Aplikasi hanya membaca file yang sudah dihitung (reports/, models/); tidak ada pelatihan di sini.

Jalankan dari root proyek:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src import complaints
from src.config import METRICS_FILE, REPORTS_DIR
from src.data import ensure_clean, load_clean
from src.label_sample import ASPECTS
from src.predict import load_model

REPO_URL = "https://github.com/batakers/keluhan-pembeli-tokopedia"
COSTS_FILE = REPORTS_DIR / "model_costs.csv"
MAX_EXAMPLES = 3

ASPECT_LABELS = {
    "damaged": "Rusak / tidak berfungsi",
    "wrong_item": "Salah kirim",
    "not_as_described": "Tidak sesuai deskripsi",
    "poor_quality": "Kualitas buruk",
    "incomplete": "Tidak lengkap",
    "shipping": "Pengiriman",
    "packaging": "Kemasan",
    "seller_service": "Pelayanan penjual",
    "price_value": "Harga tidak sepadan",
    "vague": "Tidak spesifik / tidak terdeteksi",
    "other": "Lainnya",
}


@st.cache_resource
def get_sentiment_model():
    return load_model()


@st.cache_resource
def get_complaint_model():
    """Model tagger TF-IDF kalau terpilih; None kalau tagger kata kunci atau belum ada."""
    if not complaints.CHOICE_FILE.exists() or not complaints.TAGGER_FILE.exists():
        return None
    return joblib.load(complaints.TAGGER_FILE)


@st.cache_data
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def get_reviews() -> pd.DataFrame:
    ensure_clean()
    return load_clean()[["review_id", "review"]]


MIN_SUPPORT_FOR_RATIO = 8


def decimal_id(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def percent_id(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def prevalence_note() -> str:
    """Kalimat (4) keterangan: bias porsi tebakan tagger terhadap porsi label, dibaca dari file."""
    if not complaints.PREVALENCE_FILE.exists() or not complaints.EVAL_FILE.exists():
        return ""
    prevalence = read_csv(str(complaints.PREVALENCE_FILE)).set_index("aspect")
    evaluation = read_csv(str(complaints.EVAL_FILE))
    support = evaluation[evaluation["tagger"] == "tfidf"].set_index("aspect")["support"]
    aspects = [a for a in ASPECTS if a != "vague" and support.get(a, 0) >= MIN_SUPPORT_FOR_RATIO]
    ratios = prevalence.loc[aspects, "ratio_test"].dropna()
    if ratios.empty:
        return ""
    vague = prevalence.loc["vague"]
    return (
        f" (4) Penanda cenderung meremehkan porsi jenis keluhan: di data uji, porsi tebakannya sekitar "
        f"{decimal_id(ratios.min())}-{decimal_id(ratios.max())} kali porsi label untuk jenis yang punya minimal "
        f"{MIN_SUPPORT_FOR_RATIO} contoh positif di data uji. Sebaliknya, porsi \"tidak terdeteksi\" jauh lebih besar dari "
        f"label ({percent_id(vague['tagger_share_test'])} vs {percent_id(vague['label_share_test'])}). Jadi angka di grafik sebaiknya "
        f"dibaca sebagai batas bawah kasar."
    )


def show_missing(path: Path, hint: str) -> None:
    st.info(f"{path.name} belum ada. {hint}")


def page_categories() -> None:
    st.title("Keluhan per kategori")
    st.caption(
        "Apa yang paling sering dikeluhkan pembeli di tiap kategori produk Tokopedia? "
        "Porsi dihitung di antara ulasan negatif; satu ulasan boleh punya lebih dari satu jenis keluhan."
    )
    if not complaints.SHARES_FILE.exists() or not complaints.TAGGED_FILE.exists():
        show_missing(complaints.SHARES_FILE, "Jalankan `python -m src.complaints` setelah label selesai.")
        return

    shares = read_csv(str(complaints.SHARES_FILE))
    shares = shares.assign(label=shares["aspect"].map(ASPECT_LABELS))
    categories = shares["category"].unique().tolist()

    st.subheader("Ringkasan semua kategori")
    heat = shares.assign(text=(shares["share"] * 100).round(0).astype(int).astype(str) + "%")
    base = alt.Chart(heat).encode(
        x=alt.X(
            "label:N",
            sort=[ASPECT_LABELS[a] for a in ASPECTS],
            title=None,
            axis=alt.Axis(labelAngle=-45, labelLimit=220, labelOverlap=False),
        ),
        y=alt.Y(
            "category:N",
            sort=categories[-1:] + categories[:-1],
            title=None,
            axis=alt.Axis(labelLimit=220, labelOverlap=False),
        ),
    )
    chart = base.mark_rect().encode(
        color=alt.Color("share:Q", title="Porsi", scale=alt.Scale(scheme="oranges"), legend=alt.Legend(format="%"))
    ) + base.mark_text(fontSize=10).encode(text="text:N")
    st.altair_chart(chart.properties(height=max(300, 26 * len(categories))), width="stretch")

    st.subheader("Rincian satu kategori")
    choice = st.selectbox("Kategori", categories)
    subset = shares[shares["category"] == choice]
    n = int(subset["n"].iloc[0])
    st.write(f"**{n}** ulasan negatif di kategori ini. Garis menunjukkan selang kepercayaan 95% (Wilson).")
    order = subset.sort_values("share", ascending=False)["label"].tolist()
    bars = alt.Chart(subset).encode(y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)))
    detail = bars.mark_bar().encode(
        x=alt.X("share:Q", title="Porsi ulasan negatif", axis=alt.Axis(format="%")),
        tooltip=["label", "k", "n", alt.Tooltip("share:Q", format=".1%")],
    ) + bars.mark_rule(color="black").encode(x="ci_low:Q", x2="ci_high:Q")
    st.altair_chart(detail, width="stretch")

    st.subheader("Contoh ulasan")
    st.caption("Contoh dipilih dari tebakan penanda, jadi bisa ada yang keliru.")
    tagged = read_csv(str(complaints.TAGGED_FILE))
    tagged = tagged if choice == complaints.ALL_CATEGORIES else tagged[tagged["category"] == choice]
    reviews = get_reviews()
    ordered = subset.sort_values("share", ascending=False)
    for _, row in ordered.iterrows():
        matches = tagged[tagged[row["aspect"]] == 1]
        if matches.empty:
            continue
        with st.expander(f"{ASPECT_LABELS[row['aspect']]} ({int(row['k'])} ulasan)"):
            sample = matches.sample(min(MAX_EXAMPLES, len(matches)), random_state=0)
            texts = sample.merge(reviews, on="review_id", how="left")["review"]
            for text in texts:
                st.markdown(f"> {text}")

    st.caption(
        "Catatan penting: (1) Selang kepercayaan hanya mencakup ketidakpastian karena jumlah sampel, "
        "bukan kesalahan penanda keluhan. (2) Jumlah ulasan per kategori di PRDECT-ID diatur oleh penyusun "
        "dataset, jadi ini bukan angka prevalensi di seluruh Tokopedia. (3) Label keluhan untuk melatih dan "
        "menguji penanda dibuat oleh AI, bukan manusia." + prevalence_note()
    )


def page_try_review() -> None:
    st.title("Coba ulasan")
    st.write("Tempel satu ulasan berbahasa Indonesia untuk melihat prediksi sentimen dan jenis keluhannya.")
    text = st.text_area("Ulasan", height=140, placeholder="Contoh: barang rusak dan penjual tidak membalas chat")
    if not st.button("Analisis", type="primary"):
        return
    if not text.strip():
        st.warning("Tulis ulasan dulu.")
        return

    model = get_sentiment_model()
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    label = classes[int(proba.argmax())]
    shown = "Negatif" if label == "negative" else "Positif"
    st.metric("Sentimen", shown)
    st.caption(f"Peluang menurut model: {proba.max():.0%}")

    if label != "negative":
        st.write("Ulasan positif, jadi jenis keluhan tidak dicari.")
    elif not complaints.CHOICE_FILE.exists():
        show_missing(complaints.CHOICE_FILE, "Penanda keluhan belum dilatih.")
    else:
        tags = complaints.tag_complaints([text], model=get_complaint_model()).iloc[0]
        found = [ASPECT_LABELS[a] for a in ASPECTS if tags[a] == 1]
        st.write("**Jenis keluhan terdeteksi:** " + ", ".join(found))

    st.caption(
        "Aplikasi ini memakai model TF-IDF (macro F1 di val 0,966; tidak dinilai di test), bukan IndoBERT final "
        "(macro F1 di test 0,983). Model IndoBERT berukuran 498,5 MB, melebihi batas 100 MB per file GitHub "
        "sehingga tidak bisa disimpan di repo GitHub yang dipakai Streamlit Community Cloud."
    )


def page_about() -> None:
    st.title("Tentang model")
    tables = [
        ("Perbandingan model sentimen (macro F1)", METRICS_FILE, "Jalankan `python -m src.baseline`."),
        ("Biaya tiap model", COSTS_FILE, "Jalankan `python -m src.baseline`."),
        (
            "Ketepatan penanda keluhan (porsi uji, per jenis keluhan)",
            complaints.EVAL_FILE,
            "Jalankan `python -m src.complaints` setelah label selesai.",
        ),
        (
            "Porsi tebakan penanda vs label",
            complaints.PREVALENCE_FILE,
            "Jalankan `python -m src.complaints` setelah label selesai.",
        ),
        (
            "Kesepakatan dua pelabel AI (100 ulasan)",
            complaints.AGREEMENT_FILE,
            "Jalankan `python -m src.complaints` setelah label selesai.",
        ),
    ]
    for title, path, hint in tables:
        st.subheader(title)
        if path.exists():
            st.dataframe(read_csv(str(path)), width="stretch", hide_index=True)
        else:
            show_missing(path, hint)

    per_category = ""
    if complaints.SHARES_FILE.exists():
        shares = read_csv(str(complaints.SHARES_FILE))
        sizes = shares[shares["category"] != complaints.ALL_CATEGORIES].groupby("category")["n"].first()
        per_category = f"{sizes.min()}–{sizes.max()}"

    st.subheader("Keterbatasan")
    st.markdown(
        "- Data PRDECT-ID memuat 5.400 ulasan dari 29 kategori; jumlah ulasan per kategori dipilih penyusun dataset, "
        "bukan sampel acak dari Tokopedia.\n"
        "- Label sentimen dan emosi dari dataset hampir mengikuti rating bintang, jadi model hanya memakai teks.\n"
        "- Emoji di data sudah rusak menjadi `??`; semuanya diperlakukan sebagai satu token.\n"
        "- Label jenis keluhan dibuat oleh AI dan dicek oleh pelabel AI kedua, jadi ketepatan penanda berarti "
        "kecocokan dengan label AI, bukan dengan penilaian manusia.\n"
        f"- Tiap kategori hanya punya {per_category or 'sedikit'} ulasan negatif, sehingga porsi keluhan punya selang kepercayaan lebar."
    )
    st.markdown(f"Kode dan dokumentasi: [{REPO_URL}]({REPO_URL})")


st.set_page_config(page_title="Keluhan Pembeli Tokopedia", layout="wide")
navigation = st.navigation(
    [
        st.Page(page_categories, title="Keluhan per kategori", url_path="keluhan", default=True),
        st.Page(page_try_review, title="Coba ulasan", url_path="coba"),
        st.Page(page_about, title="Tentang model", url_path="tentang"),
    ]
)
navigation.run()
