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
├── requirements-gpu.txt    tambahan untuk Kaggle/Colab (IndoBERT)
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
python -m src.baseline      # baseline sentimen -> reports/metrics.csv
```

`data/splits/splits.csv` sudah tersedia. Jangan jalankan ulang `src.split` kecuali memang ingin mengganti pembagian data.

## Hasil

_Akan diisi: perbandingan model, jenis keluhan per kategori, tautan aplikasi._

## Sumber data

Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks. *Data in Brief*, 44, 108554. https://doi.org/10.1016/j.dib.2022.108554
