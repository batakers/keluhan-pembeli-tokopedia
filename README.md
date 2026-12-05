# Keluhan Pembeli Tokopedia: Analisis Sentimen dan Jenis Keluhan

> **Status:** sedang dikerjakan. README ini ditulis ulang di akhir proyek (lihat `docs/RENCANA.md`, Minggu 4).

## Masalah

Penjual online butuh tahu **apa** yang membuat pembeli kecewa, bukan hanya **berapa banyak** ulasan negatif. Proyek ini menjawab:

1. Seberapa baik sentimen ulasan bisa ditebak dari teksnya saja? Apakah model besar (IndoBERT) benar-benar lebih baik dari model sederhana (TF-IDF)?
2. Jenis keluhan apa yang paling sering muncul (barang rusak, tidak sesuai deskripsi, pengiriman, pelayanan penjual, dan lain-lain)?
3. Apakah jenis keluhan berbeda antar kategori produk?

## Data

- **PRDECT-ID** (Sutoyo dkk., 2022): 5.400 ulasan produk Tokopedia berbahasa Indonesia dari 29 kategori, dengan label sentimen dan emosi.
- Diunduh otomatis dari repo GitHub resmi penulis dan dicocokkan hash-nya (`python -m src.download`).
- Karakteristik penting dan keterbatasannya: [`docs/SUMBER-DATA.md`](docs/SUMBER-DATA.md).

## Pendekatan

```
PRDECT-ID  ->  src/download.py  ->  src/data.py (rapikan, buang duplikat)  ->  src/split.py (train/val/test per produk)
                                                                                    |
                    +---------------------------------------------------------------+
                    v                                                               v
      Sentimen: baseline, TF-IDF, IndoBERT                    Keluhan: label manual -> tagger -> porsi per kategori
      (src/baseline.py, src/train_indobert.py)                (src/label_sample.py, src/complaints.py)
                    |                                                               |
                    +-------------------------> app/streamlit_app.py <--------------+
```

## Struktur folder

```
.
├── CLAUDE.md               instruksi untuk Claude Code
├── README.md
├── requirements.txt        untuk laptop
├── requirements-gpu.txt    tambahan untuk IndoBERT (GPU)
├── docs/
│   ├── RENCANA.md          rencana kerja 4 minggu + checklist
│   ├── SUMBER-DATA.md      karakteristik dan keterbatasan data
│   └── TAKSONOMI-KELUHAN.md  definisi jenis keluhan + panduan melabel
├── data/
│   ├── raw/                file asli (tidak di-commit, unduh ulang dengan src.download)
│   ├── processed/          data bersih (tidak di-commit)
│   ├── splits/splits.csv   pembagian train/val/test (di-commit, jangan dibuat ulang)
│   └── labels/             label keluhan manual (di-commit)
├── src/                    kode
├── app/                    aplikasi Streamlit
├── models/                 model tersimpan (tidak di-commit)
├── notebooks/              eksplorasi
└── reports/                metrik dan grafik
```

## Cara menjalankan (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv     # Python 3.12; pilih versi yang sama saat deploy ke Streamlit Cloud
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.download      # unduh PRDECT-ID + cek hash
python -m src.data          # data/processed/reviews.csv
python -m src.baseline      # baseline + TF-IDF -> reports/metrics.csv, models/sentiment_tfidf.joblib
```

IndoBERT butuh GPU NVIDIA, di environment terpisah (cara di Kaggle/Colab: docstring `src/train_indobert.py`):

```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt -r requirements-gpu.txt
python -m src.train_indobert --lr 2e-5 --run-name indobert_lr2e5   # diulang untuk 3e-5 dan 5e-5
```

Lalu, di `.venv` biasa:

```powershell
python -m src.score_predictions reports/predictions_indobert_lr2e5_val.csv --model indobert_lr2e5
python -m src.select_final      # pilih model final dengan val -> reports/final_selection.json
```

`data/splits/splits.csv` sudah tersedia. Jangan jalankan ulang `src.split` kecuali memang ingin mengganti pembagian data.

## Hasil

### Sentimen dari teks saja

Macro F1 dengan selang kepercayaan 95% (bootstrap). Model dipilih dengan `val` (530 ulasan). `test` (1.061 ulasan) hanya dipakai **sekali**, untuk model final.

| Model | Macro F1 val (95% CI) | Macro F1 test (95% CI) |
|---|---|---|
| Baseline kelas terbanyak | 0,342 (0,324–0,361) | – |
| TF-IDF kata + Naive Bayes | 0,934 (0,913–0,953) | – |
| TF-IDF kata + Logistic Regression | 0,953 (0,934–0,970) | – |
| TF-IDF karakter + Logistic Regression + normalisasi kata gaul | 0,966 (0,951–0,981) | – |
| **IndoBERT** (`indobert-base-p1`, lr 2e-5, epoch 2) | **0,985 (0,974–0,994)** | **0,983 (0,975–0,991)** |

Semua konfigurasi ada di `reports/metrics.csv` dan `reports/tfidf_comparison.csv`.

- **Selisihnya berarti.** IndoBERT − TF-IDF terbaik di val = +0,019, dengan selang bootstrap berpasangan 0,006–0,034, jadi tidak memuat 0. Aturan memilih ditulis sebelum skor IndoBERT dilihat (`docs/RENCANA.md`); hasilnya di `reports/final_selection.json`.
- **Kesalahan di val turun dari 18 ke 8.** IndoBERT memperbaiki 13 kesalahan TF-IDF dan membuat 3 kesalahan baru.
- **Sisa kesalahan kebanyakan karena labelnya ambigu.** 6 dari 8 kesalahan IndoBERT adalah ulasan campuran berbintang 3, dan labelnya tidak konsisten. Contoh: "Berfungsi tapi sayangnya penyok" berlabel positif, tapi "Pengiriman oke, jahitannya oke, cuma pas dapet yang kancingnya rusak" berlabel negatif. Analisis kesalahan: `notebooks/02_analisis_kesalahan.ipynb`.
- **Skor val dan test hampir sama** (0,985 vs 0,983), jadi memilih model lewat val tidak membuat angkanya terlalu optimistis. Padahal pemilihan ini sedikit menguntungkan IndoBERT: learning rate (3 nilai) dan epoch-nya dipilih langsung di val.
- **TF-IDF tidak dinilai di test**, karena test hanya untuk model final.
- **Batasan:** skor setinggi ini berlaku untuk PRDECT-ID, yang sampelnya sengaja seimbang per kategori (`docs/SUMBER-DATA.md`). Belum tentu sama untuk ulasan Tokopedia pada umumnya.

**Biaya**, dari `reports/model_costs.csv`:

| | TF-IDF | IndoBERT |
|---|---|---|
| Ukuran model | 0,69 MB | 498,5 MB (sekitar 700×) |
| Lama latih | 0,7 detik di CPU laptop | 93 detik per run di GPU RTX 5070 Laptop (3 run) |
| Prediksi per ulasan (CPU laptop, satu per satu) | sekitar 0,4–0,5 ms | sekitar 34 ms (sekitar 65–85×) |

IndoBERT lebih akurat secara berarti, tapi jauh lebih besar dan lambat. 34 ms per ulasan masih terasa instan untuk satu pengguna aplikasi. Yang lebih berat adalah ukuran model ditambah PyTorch saat deploy; ini diputuskan di Minggu 4.

Catatan pelaksanaan:
- IndoBERT dilatih di GPU laptop (RTX 5070; torch 2.15.0+cu132, transformers 5.24.1), bukan di Kaggle seperti rencana awal. Skripnya sama.
- Latensi CPU di `reports/indobert_lr*_run.json` berselisih 33–53 ms antar-run karena laptop sedang sibuk. Angka di tabel diukur ulang tiga kali saat laptop tidak sibuk (34,3–34,8 ms).

_Akan diisi: jenis keluhan per kategori, tautan aplikasi._

## Sumber data

Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks. *Data in Brief*, 44, 108554. https://doi.org/10.1016/j.dib.2022.108554
