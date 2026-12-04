"""Aplikasi Streamlit (Minggu 4). Status: kerangka.

Rencana halaman:
1. Keluhan per kategori: pilih kategori produk, lihat jenis keluhan terbanyak beserta selang
   kepercayaannya dan contoh ulasan asli.
2. Coba ulasan: tempel satu ulasan, lihat prediksi sentimen dan jenis keluhannya.
3. Tentang model: perbandingan model (dari reports/metrics.csv) dan keterbatasan data.

Pakai data dan model yang sudah dihitung sebelumnya (file kecil di reports/ dan models/).
Jangan melatih model di dalam aplikasi. Batas memori Streamlit Community Cloud kecil, jadi
model besar seperti IndoBERT kemungkinan tidak muat; uji dulu sebelum memutuskan.

Jalankan dari root proyek:  streamlit run app/streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="Keluhan Pembeli Tokopedia", layout="wide")
st.title("Keluhan Pembeli Tokopedia")
st.info("Sedang dikerjakan. Lihat docs/RENCANA.md (Minggu 4).")
