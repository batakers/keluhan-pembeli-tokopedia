"""Penanda jenis keluhan (complaint tagger) untuk ulasan negatif, dan ringkasan per kategori (Minggu 3).

Status: wilson_ci() sudah jadi; sisanya TODO (lihat docs/RENCANA.md Minggu 3).

Rencana:
1. Faiz memberi label manual pada data/labels/to_label.csv (lihat src/label_sample.py).
2. Bagi label itu: sebagian untuk membangun tagger, sebagian disisihkan untuk mengukur
   ketepatannya (precision dan recall per jenis keluhan).
3. Bandingkan dua pendekatan:
   a. Aturan kata kunci (mudah dijelaskan, cepat).
   b. Classifier TF-IDF multi-label (satu model biner per jenis keluhan).
4. Terapkan tagger terbaik ke semua ulasan negatif, lalu hitung porsi tiap jenis keluhan
   per kategori produk, lengkap dengan selang kepercayaan (tiap kategori hanya punya
   sekitar 100-120 ulasan negatif, jadi angkanya tidak boleh ditampilkan seolah pasti).
"""
from __future__ import annotations

import math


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


def tag_complaints(reviews):
    raise NotImplementedError("Minggu 3: implementasikan tagger keluhan (lihat docs/RENCANA.md).")


def share_by_category(tagged):
    raise NotImplementedError("Minggu 3: porsi keluhan per kategori + wilson_ci().")
