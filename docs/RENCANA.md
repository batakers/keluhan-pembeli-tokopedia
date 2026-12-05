# Rencana Kerja — 4 Minggu

Pelajaran dari proyek harga pangan: proyek itu selesai dalam dua hari, tapi bagian tersulit adalah bisa menjelaskan setiap keputusannya. Di proyek ini, kecepatan bukan target. Satu item selesai berarti kodenya jalan **dan** Faiz bisa menjelaskan kenapa dikerjakan dengan cara itu.

## Sudah disiapkan (5 Des 2026)

- [x] Struktur folder, `README.md`, `CLAUDE.md`, `requirements.txt`
- [x] `src/download.py`: unduh PRDECT-ID dari GitHub resmi + cek sha256
- [x] `src/data.py`: rapikan kolom, validasi, buang 95 duplikat teks → 5.305 ulasan
- [x] `src/split.py`: split per produk berstrata emosi → `data/splits/splits.csv` (train 3.714 / val 530 / test 1.061)
- [x] `src/evaluate.py`: macro F1 + selang kepercayaan bootstrap + confusion matrix
- [x] `src/baseline.py`: baseline kelas terbanyak (macro F1 val 0,342), sebagai contoh dan batas bawah
- [x] `src/label_sample.py`: sampel 520 ulasan negatif (20 per kategori) untuk dilabel manual
- [x] Pemeriksaan awal data: `docs/SUMBER-DATA.md`

## Minggu 1 — Kenali data

- [x] Buat virtual env, `pip install -r requirements.txt`, `git init`, buat repo GitHub publik, commit pertama (Python 3.12)
- [x] Jalankan `python -m src.download`, `python -m src.data`, `python -m src.baseline` (5.305 ulasan, macro F1 val baseline 0,342)
- [ ] Baca `docs/SUMBER-DATA.md` sampai paham tiga jebakan: rating ≈ sentimen, sampel sengaja seimbang, duplikat
- [x] Notebook `notebooks/01_eksplorasi.ipynb`: panjang ulasan per sentimen, kata paling khas per sentimen, contoh ulasan bintang 3 (paling ambigu), bahasa gaul dan salah ketik yang sering muncul. Temuan tambahan: emoji di data hilang menjadi "??" (dicatat di `docs/SUMBER-DATA.md`)
- [x] Baca 100 ulasan negatif acak, lalu revisi `docs/TAKSONOMI-KELUHAN.md` (versi 2: tambah `wrong_item`, batas antar-jenis diperjelas)
- [ ] Faiz membaca sendiri `data/interim/negative_sample_100.csv` (dibuat oleh notebook bagian 6) dan menyetujui atau mengubah taksonomi versi 2, **sebelum** melabel di Minggu 3

**Selesai kalau:** Faiz bisa menjelaskan tanpa catatan kenapa split dibuat per produk dan kenapa rating tidak boleh jadi fitur.

## Minggu 2 — Model sentimen

- [x] `tfidf_models()` di `src/baseline.py`: Logistic Regression, Linear SVM, Naive Bayes. Bandingkan fitur kata vs karakter n-gram di data val
  - Terbaik: karakter n-gram + Logistic Regression + normalisasi kata gaul, macro F1 val 0,966 (0,951–0,981). Enam konfigurasi teratas tidak berbeda berarti (bootstrap berpasangan); hanya Naive Bayes yang jelas lebih buruk. Hasil: `reports/tfidf_comparison.csv`
  - Catatan jujur: grid C Logistic Regression diperluas dari maks. 30 ke 300 setelah run pertama, karena C terpilih (lewat CV di train) berada di ujung grid
- [x] Analisis kesalahan: baca 30 ulasan yang salah ditebak model terbaik. Ada pola? (sarkasme, negasi "tidak buruk", ulasan campuran)
  - `notebooks/02_analisis_kesalahan.ipynb`. Di val hanya ada 18 kesalahan, jadi ditambah 12 dari prediksi out-of-fold di train. Pola utama: ulasan campuran di bintang 3–4 dan negasi. Sarkasme tidak ditemukan
- [x] IndoBERT di Kaggle/Colab (`src/train_indobert.py`, `requirements-gpu.txt`). Catat lama training dan waktu prediksi per ulasan di CPU
  - Dilatih di GPU laptop (RTX 5070, disetujui Faiz), bukan Kaggle; skripnya sama. Sekitar 93 detik per run, model 498,5 MB, sekitar 34 ms per ulasan di CPU laptop. Detail: `reports/indobert_lr*_run.json`, `reports/model_costs.csv`
- [x] Pilih model final memakai val, **baru** evaluasi sekali di test. Simpan semua angka ke `reports/metrics.csv`
  - Aturan memilih, ditulis **sebelum** melihat skor IndoBERT:
    1. IndoBERT dicoba dengan learning rate 2e-5, 3e-5, dan 5e-5 (resep standar BERT); pengaturan lain tetap (4 epoch, batch 16, panjang maks. 128 token). Run terbaik dipilih dengan macro F1 val. Ini sedikit menguntungkan IndoBERT, karena lr dan epoch-nya dipilih langsung di val, sedangkan hyperparameter TF-IDF dipilih dengan CV di train
    2. Run IndoBERT terbaik dibandingkan dengan `tfidf_char_logreg_slang` memakai bootstrap berpasangan di val (selisih IndoBERT − TF-IDF)
    3. IndoBERT jadi model final hanya kalau batas bawah selang selisihnya > 0. Kalau tidak, TF-IDF yang dipilih, karena jauh lebih kecil dan cepat
    4. Hanya model final yang dinilai di test, satu kali
  - Hasil (`python -m src.select_final` → `reports/final_selection.json`): IndoBERT lr 2e-5 terbaik di val, 0,985 vs TF-IDF 0,966. Selisih +0,019 (0,006–0,034), jadi **IndoBERT model final**. Test, dinilai sekali: **0,983 (0,975–0,991)**
- [x] Tulis perbandingannya, termasuk biaya (ukuran model, waktu prediksi), bukan hanya skor
  - README, bagian Hasil

**Selesai kalau:** ada tabel perbandingan model dengan selang kepercayaan, dan jelas apakah selisihnya berarti.

## Minggu 3 — Jenis keluhan

- [x] Jalankan `python -m src.label_sample` → `data/labels/to_label.csv`
  - 520 ulasan dari 26 kategori. Kolom `tagger_split` (build/test per produk) dan `data/interim/check_sample.csv` (100 ulasan build untuk pelabel kedua) dibuat sekalian, sebelum melabel
- [x] ~~**Faiz melabel sendiri** 520 ulasan itu (Excel atau Google Sheets), dalam beberapa sesi~~
  - **Diubah (5 Des 2026):** atas keputusan Faiz, 520 label dibuat oleh AI (Devin) dengan taksonomi versi 2 tanpa revisi. Ditulis jujur di README dan `CLAUDE.md`
- [x] Cek konsistensi: label ulang 50 ulasan beberapa hari kemudian (lihat `docs/TAKSONOMI-KELUHAN.md`)
  - Diganti: pelabel AI kedua yang tidak melihat label pertama melabel 100 ulasan (`data/labels/check_labels.csv`). Set jenis keluhan sama persis di 89 dari 100 ulasan; kappa ≥ 0,85 kecuali `incomplete` 0,71 (`reports/label_agreement.csv`)
- [x] Bagi label: sekitar 70% untuk membangun tagger, 30% untuk menguji
  - Per produk: build 364, test 156
- [x] Tagger A: aturan kata kunci. Tagger B: TF-IDF multi-label. Ukur precision dan recall per jenis keluhan di 30% data uji
  - Micro-F1 test: kata kunci 0,533 (0,766 di build, jadi overfit), TF-IDF 0,682 → TF-IDF terpilih (aturan: micro-F1 tertinggi di test, ditulis sebelum dijalankan). `reports/tagger_eval.csv`
- [x] Terapkan tagger terbaik ke semua ulasan negatif. Hitung porsi tiap jenis keluhan per kategori dengan `wilson_ci()`
  - 2.752 ulasan negatif → `reports/complaint_shares.csv`. Tagger meremehkan porsi (0,69–1,00× label) dan membesar-besarkan "tidak terdeteksi" (`reports/tagger_prevalence.csv`)
- [x] Temuan dalam kalimat biasa: 3–5 poin, masing-masing dengan "artinya untuk penjual"
  - Lima temuan di README, bagian Hasil

**Selesai kalau:** ada tabel porsi keluhan per kategori lengkap dengan selang kepercayaan, dan angka ketepatan tagger.

## Minggu 4 — Aplikasi dan publikasi

- [x] Aplikasi Streamlit (`app/streamlit_app.py`): halaman keluhan per kategori, coba ulasan, tentang model
- [x] Cek apakah model final muat di Streamlit Community Cloud. Kalau IndoBERT terlalu berat, aplikasi memakai model TF-IDF dan README menjelaskan alasannya
  - Aplikasi memakai TF-IDF: model IndoBERT 498,5 MB melebihi batas 100 MB per file GitHub
- [x] Deploy ke Streamlit Community Cloud dari repo GitHub (6 Des 2026, Python 3.12): https://keluhan-pembeli-tokopedia.streamlit.app
- [x] Tulis ulang `README.md`: masalah → data dan keterbatasannya → pendekatan → hasil → keterbatasan → tautan aplikasi. Tambah `README.en.md`
  - Tautan aplikasi sudah ditambahkan di bagian ringkasan README
- [ ] Tambahkan ke portofolio

**Selesai kalau:** aplikasi bisa dibuka lewat tautan publik, dan README menjawab ketiga pertanyaan di bagian "Masalah".
