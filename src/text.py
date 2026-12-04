"""Pembersihan teks ulasan. Dipakai SEMUA model (TF-IDF, IndoBERT) dan aplikasi Streamlit,
supaya teks diperlakukan sama persis saat latihan dan saat dipakai.

Dasar keputusan: notebooks/01_eksplorasi.ipynb (bagian 1d, 5b, 5e).
- Emoji di PRDECT-ID sudah rusak menjadi "??" atau karakter pengganti \ufffd. Di aplikasi,
  pengguna mengetik emoji asli. Ketiganya diganti satu token yang sama, EMOJI_TOKEN.
  Konsekuensi yang diterima: "??" yang memang tanda tanya ganda ("kok gini??") ikut terganti.
- Huruf yang diulang 3 kali atau lebih dipadatkan jadi 1 ("mantappp" -> "mantap").
  Konsekuensi yang diterima: kata dengan huruf ganda asli yang ikut dipanjangkan rusak
  ("maaaf" -> "maf"); jarang terjadi.
- Kata gaul TIDAK dinormalisasi secara default. normalize_slang() tersedia untuk diuji di val
  (lihat src/baseline.py).
"""
from __future__ import annotations

import re

EMOJI_TOKEN = "xemoji"

_EMOJI = re.compile(r"\?{2,}|\ufffd|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")
_ELONGATED = re.compile(r"([a-z])\1{2,}")
_SPACES = re.compile(r"\s+")
_WORD = re.compile(r"\b\w+\b")

# Dari notebooks/01_eksplorasi.ipynb bagian 5a. Hanya singkatan dan ejaan tidak baku yang
# maknanya jelas; kata ganti ("aku", "gw") dan kata pinjaman ("seller") dibiarkan.
SLANG = {
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "ngak": "tidak", "enggak": "tidak", "engga": "tidak", "kagak": "tidak",
    "sdh": "sudah", "udah": "sudah", "udh": "sudah", "dah": "sudah",
    "blm": "belum", "blum": "belum",
    "bgt": "banget", "bngt": "banget",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "tp": "tapi", "tpi": "tapi", "sy": "saya",
    "utk": "untuk", "krn": "karena", "karna": "karena", "jg": "juga", "jd": "jadi", "brg": "barang",
    "kalo": "kalau", "klo": "kalau", "sampe": "sampai", "pake": "pakai",
    "recommend": "recommended", "recomended": "recommended", "rekomen": "recommended",
    "rekomended": "recommended",
}


def clean_text(text: str) -> str:
    """Huruf kecil, satukan emoji jadi EMOJI_TOKEN, padatkan huruf berulang, rapikan spasi."""
    text = _EMOJI.sub(f" {EMOJI_TOKEN} ", str(text).lower())
    text = _ELONGATED.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def normalize_slang(text: str) -> str:
    """clean_text() lalu ganti singkatan di SLANG dengan bentuk bakunya."""
    return _WORD.sub(lambda m: SLANG.get(m.group(0), m.group(0)), clean_text(text))
