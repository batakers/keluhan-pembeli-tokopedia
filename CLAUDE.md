# CLAUDE.md — Proyek Keluhan Pembeli Tokopedia

## Tentang proyek ini

Proyek portofolio Data Science kedua milik Faiz (mahasiswa S1 Informatika), setelah proyek harga pangan Jabodetabek. Fokusnya NLP: klasifikasi sentimen ulasan dan analisis jenis keluhan per kategori produk. Targetnya magang/kerja sebagai Data Scientist.

- Pertanyaan, alur, dan struktur folder: `README.md`
- Rencana kerja dan checklist: `docs/RENCANA.md` — **baca ini dulu untuk tahu posisi pekerjaan saat ini**
- Karakteristik dan jebakan data: `docs/SUMBER-DATA.md` — **baca sebelum membuat model apa pun**
- Definisi jenis keluhan: `docs/TAKSONOMI-KELUHAN.md`

## Cara bekerja dengan Faiz

- Komunikasi dalam **Bahasa Indonesia**; istilah teknis tetap dalam bahasa Inggris.
- Proyek ini akan ditanyakan saat interview. Jelaskan setiap keputusan penting secara singkat (kenapa cara ini, apa alternatifnya).
- **Setelah setiap milestone selesai, ajukan 2–3 pertanyaan singkat ke Faiz** tentang keputusan yang baru diambil (misalnya "kenapa split per produk?"), dan tunggu jawabannya. Kalau jawabannya keliru, jelaskan ulang. Tujuannya memastikan Faiz paham, bukan sekadar proyeknya selesai.
- Jangan mengerjakan beberapa minggu sekaligus dalam satu sesi. Selesaikan satu item, centang di `docs/RENCANA.md`, lalu sampaikan langkah berikutnya.
- Jujur soal hasil: kalau IndoBERT tidak lebih baik dari TF-IDF, tulis apa adanya.

## Aturan data dan evaluasi (wajib)

- **Label keluhan di `data/labels/`:** awalnya harus dibuat Faiz sendiri. Pada 5 Des 2026 Faiz memutuskan label dibuat oleh AI (Devin) dan dicek oleh pelabel AI kedua yang tidak melihat label pertama. Akibatnya, angka ketepatan tagger berarti kecocokan dengan label AI, bukan dengan penilaian manusia. Ini **wajib** ditulis jujur di README; jangan pernah menyebut label ini "manual" atau "dibuat manusia". Label yang sudah ada jangan diubah diam-diam; perubahan dicatat.
- **Fitur model sentimen hanya teks ulasan.** Jangan pakai `customer_rating` atau `emotion` sebagai fitur: di data ini rating hampir menentukan label sentimen (data leakage).
- **Pembagian data sudah dikunci** di `data/splits/splits.csv` (per produk, berstrata emosi). Selalu baca lewat `src.split.load_splits()`. Jangan membuat ulang split.
- Pilih model dan hyperparameter dengan split `val`. Split `test` hanya dipakai sekali di akhir untuk model final. Catat di README kalau aturan ini pernah dilanggar.
- Semua model dievaluasi dengan `src/evaluate.py` (macro F1 + selang kepercayaan bootstrap), supaya perbandingannya adil.
- `data/raw/` tidak boleh diedit. Semua pembersihan lewat kode.

## Aturan kode

- Nama kolom, fungsi, dan variabel dalam **bahasa Inggris** (`snake_case`). Komentar dan docstring boleh Bahasa Indonesia.
- Logika yang dipakai ulang dipindah dari notebook ke `src/`. Notebook hanya untuk eksplorasi.
- Jalankan script sebagai modul dari root proyek: `python -m src.data`, dan seterusnya.
- Training IndoBERT butuh GPU: di GPU laptop (RTX 5070, environment terpisah dengan torch versi CUDA; lihat `requirements-gpu.txt`) atau Kaggle/Colab. Jangan di CPU. Model TF-IDF dan aplikasi cukup di `.venv` biasa.

## Lingkungan

- OS: Windows. Gunakan perintah PowerShell saat memberi instruksi ke Faiz.
- Python virtual env di `.venv`.
- Git belum di-init. Lakukan `git init` di langkah pertama, buat repo GitHub publik `keluhan-pembeli-tokopedia`, lalu commit setiap kali satu milestone selesai.
- Dokumen kerja agen AI (spesifikasi, rencana implementasi, folder `docs/superpowers/`) jangan dimasukkan ke repo publik; sudah ada di `.gitignore`.
