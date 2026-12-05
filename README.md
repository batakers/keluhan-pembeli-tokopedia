# Keluhan Pembeli Tokopedia: Analisis Sentimen dan Jenis Keluhan

[English version](README.en.md)

Proyek NLP pada 5.305 ulasan produk Tokopedia (dataset PRDECT-ID). Ada dua tujuan: menebak sentimen ulasan dari teksnya saja, dan mencari tahu jenis keluhan apa yang paling sering muncul di tiap kategori produk.

**Ringkasan hasil**
- **Sentimen:** IndoBERT mencapai macro F1 **0,983** (0,975–0,991) di data test. Di val, IndoBERT unggul atas TF-IDF terbaik, dan selisihnya berarti: +0,019 (0,006–0,034). Konsekuensinya, model IndoBERT sekitar 700× lebih besar dan sekitar 65–85× lebih lambat di CPU.
- **Jenis keluhan:** keluhan pembeli lebih banyak soal **barangnya** daripada soal layanan. Masalah barang muncul di 79% ulasan negatif berlabel, sedangkan masalah pengiriman, kemasan, atau penjual muncul di 35%.
- **Polanya berbeda per kategori.** Di elektronik, keluhan utamanya barang rusak atau tidak berfungsi (48%). Di fashion, keluhannya salah kirim (25%), kualitas buruk (39%), dan barang tidak sesuai deskripsi (20%).
- **Aplikasi:** https://keluhan-pembeli-tokopedia.streamlit.app (atau jalankan lokal: `streamlit run app/streamlit_app.py`).

## Masalah

Penjual online butuh tahu **apa** yang membuat pembeli kecewa, bukan hanya **berapa banyak** ulasan negatif. Proyek ini menjawab:

1. Seberapa baik sentimen ulasan bisa ditebak dari teksnya saja? Apakah model besar (IndoBERT) benar-benar lebih baik dari model sederhana (TF-IDF)?
2. Jenis keluhan apa yang paling sering muncul (barang rusak, tidak sesuai deskripsi, pengiriman, pelayanan penjual, dan lain-lain)?
3. Apakah jenis keluhan berbeda antar kategori produk?

## Data dan keterbatasannya

- **PRDECT-ID** (Sutoyo dkk., 2022): 5.400 ulasan Tokopedia berbahasa Indonesia dari 29 kategori, dengan label sentimen dan emosi. Data diunduh dari repo resmi penulis, lalu hash-nya dicocokkan (`python -m src.download`). Setelah 95 teks duplikat dibuang, tersisa **5.305 ulasan**: 2.752 negatif dan 2.553 positif.
- **Rating bintang hampir menentukan sentimen.** Aturan "bintang ≥ 4 berarti positif", tanpa membaca teks sama sekali, sudah mencapai macro F1 0,986 di train. Karena itu model hanya diberi **teks ulasan**; rating dan emosi tidak dipakai sebagai fitur.
- **Sampel sengaja diatur.** Jumlah ulasan per kategori, termasuk jumlah negatif dan positifnya, ditentukan oleh penyusun dataset. Akibatnya, proporsi sentimen per kategori **bukan** gambaran Tokopedia, dan tiga kategori (Property, Tour and Travel, Precious Metal) tidak punya ulasan negatif sama sekali. Analisis keluhan karena itu dihitung sebagai porsi **di antara ulasan negatif**.
- **Teks duplikat** muncul di beberapa produk. Kalau dibiarkan, satu teks bisa masuk train dan test sekaligus.
- **Emoji sudah rusak dari sumbernya**, menjadi `??` atau karakter `\ufffd`, dan jauh lebih sering muncul di ulasan positif. Semuanya diganti dengan satu token yang sama supaya model tidak belajar jalan pintas dari pola itu.
- **Pembagian data dikunci** di `data/splits/splits.csv`: train 3.714, val 530, test 1.061. Pembagiannya **per produk**, jadi ulasan dari produk yang sama tidak bisa ada di train dan test sekaligus.

Rincian lengkap: [`docs/SUMBER-DATA.md`](docs/SUMBER-DATA.md).

## Pendekatan

```
PRDECT-ID  ->  src/download.py  ->  src/data.py (rapikan, buang duplikat)  ->  src/split.py (train/val/test per produk)
                                                                                    |
                    +---------------------------------------------------------------+
                    v                                                               v
      Sentimen: baseline, TF-IDF, IndoBERT                    Keluhan: label -> tagger -> porsi per kategori
      (src/baseline.py, src/train_indobert.py)                (src/label_sample.py, src/complaints.py)
                    |                                                               |
                    +-------------------------> app/streamlit_app.py <--------------+
```

**Sentimen**
1. Model pembanding paling sederhana menebak kelas terbanyak (macro F1 val 0,342).
2. TF-IDF dicoba dengan fitur kata dan karakter, masing-masing dengan Logistic Regression, Linear SVM, dan Naive Bayes. Hyperparameter dipilih dengan cross-validation per produk di train.
3. IndoBERT (`indobenchmark/indobert-base-p1`) dicoba dengan tiga learning rate.
4. Model final dipilih dengan val, memakai aturan yang ditulis sebelum skor IndoBERT dilihat (tapi di-commit bersama hasilnya; lihat Keterbatasan). Test dinilai **satu kali**, hanya untuk model final. Semua model dinilai dengan `src/evaluate.py`: macro F1 dan selang kepercayaan bootstrap.

**Jenis keluhan**
1. **Taksonomi 11 jenis keluhan** disusun setelah membaca 100 ulasan negatif ([`docs/TAKSONOMI-KELUHAN.md`](docs/TAKSONOMI-KELUHAN.md)).
2. **Melabel.** 520 ulasan negatif (20 per kategori, dari train dan val) diberi label multi-label. Pelabel kedua yang independen melabel ulang 100 di antaranya untuk mengukur konsistensi. Kedua pelabel adalah AI; lihat bagian Keterbatasan.
3. **Membandingkan dua tagger.** Label dibagi per produk menjadi porsi build (364) dan test (156). Dua tagger dibandingkan: aturan kata kunci dan TF-IDF multi-label. Tagger dipilih dengan micro-F1 di porsi test.
4. **Menerapkan tagger.** Tagger terpilih dipakai untuk semua 2.752 ulasan negatif. Porsi tiap jenis keluhan per kategori dihitung dengan selang kepercayaan Wilson.

## Hasil

### 1. Sentimen dari teks saja

Macro F1 dengan selang kepercayaan 95% (bootstrap). Model dipilih dengan `val` (530 ulasan). `test` (1.061 ulasan) hanya dipakai **sekali**, untuk model final.

| Model | Macro F1 val (95% CI) | Macro F1 test (95% CI) |
|---|---|---|
| Baseline kelas terbanyak | 0,342 (0,324–0,361) | – |
| TF-IDF kata + Naive Bayes | 0,934 (0,913–0,953) | – |
| TF-IDF kata + Logistic Regression | 0,953 (0,934–0,970) | – |
| TF-IDF karakter + Logistic Regression + normalisasi kata gaul | 0,966 (0,951–0,981) | – |
| **IndoBERT** (`indobert-base-p1`, lr 2e-5, epoch 2) | **0,985 (0,974–0,994)** | **0,983 (0,975–0,991)** |

Semua konfigurasi ada di `reports/metrics.csv` dan `reports/tfidf_comparison.csv`.

- **Selisihnya berarti.** IndoBERT − TF-IDF terbaik di val = +0,019, dengan selang bootstrap berpasangan 0,006–0,034, jadi tidak memuat 0. Aturan memilih ditulis di `docs/RENCANA.md` sebelum skor IndoBERT dilihat, tapi di-commit bersama hasilnya (lihat Keterbatasan); hasilnya di `reports/final_selection.json`.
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

IndoBERT lebih akurat secara berarti, tapi jauh lebih besar dan lambat. 34 ms per ulasan masih terasa instan untuk satu pengguna aplikasi. Yang lebih berat adalah ukuran model ditambah PyTorch saat deploy, sehingga aplikasi publik memakai TF-IDF (lihat Keterbatasan).

Catatan pelaksanaan:
- IndoBERT dilatih di GPU laptop (RTX 5070; torch 2.15.0+cu132, transformers 5.24.1), bukan di Kaggle seperti rencana awal. Skripnya sama.
- Latensi CPU di `reports/indobert_lr*_run.json` berselisih 33–53 ms antar-run karena laptop sedang sibuk. Angka di tabel diukur ulang tiga kali saat laptop tidak sibuk (34,3–34,8 ms).
- Skrip training otomatis menyimpan prediksi val dan test untuk setiap run. Prediksi test run lr 3e-5 dan 5e-5 ikut tersimpan di `reports/`, tapi tidak dinilai: di `reports/metrics.csv` hanya run final yang punya baris test.

### 2. Jenis keluhan

**Konsistensi antar-pelabel AI.** Kedua pelabel adalah AI: pelabel kedua melabel ulang 100 ulasan tanpa melihat label pertama. Keduanya memberi set jenis keluhan yang persis sama pada 89 dari 100 ulasan. Cohen's kappa per jenis ≥ 0,85, kecuali `incomplete` (0,71). `other` terlalu jarang untuk diukur. Perbedaan yang tersisa ada di kasus perbatasan, misalnya petunjuk pemakaian yang tidak ada: apakah `incomplete` atau `other`? Angka ini hanya menunjukkan dua AI konsisten satu sama lain, bukan bahwa labelnya sama dengan penilaian manusia. Detail: `reports/label_agreement.csv`.

**Ketepatan tagger** di porsi test (156 ulasan, 217 label positif), dibandingkan dengan label AI:

| Tagger | Micro precision | Micro recall | Micro F1 |
|---|---|---|---|
| Aturan kata kunci | 0,552 (0,483–0,619) | 0,516 (0,450–0,582) | 0,533 |
| **TF-IDF multi-label** (terpilih) | **0,702** (0,637–0,761) | **0,664** (0,598–0,723) | **0,682** |

- **Kata kunci overfit.** Skornya 0,766 di porsi build tempat pola dirancang, tapi turun ke 0,533 di test.
- **TF-IDF per jenis keluhan:**
  - Paling tepat untuk pelayanan penjual (F1 0,81) dan kemasan (0,77).
  - Paling lemah untuk kualitas buruk (0,64) dan tidak sesuai deskripsi (0,64).
  - Harga tidak sepadan (2 contoh) dan lainnya (0 contoh) terlalu jarang di test untuk dinilai.
  - Detail per jenis beserta selang kepercayaannya: `reports/tagger_eval.csv`.
- **Tagger cenderung meremehkan.** Di porsi test, porsi tebakan tagger sekitar **0,69–1,00 kali** porsi label untuk jenis keluhan yang cukup sering. Sebaliknya, "tidak terdeteksi" jauh lebih besar dari label (14,7% vs 1,3%), karena ulasan yang tidak dikenali dimasukkan ke sana (`reports/tagger_prevalence.csv`). Jadi porsi dari tagger sebaiknya dibaca sebagai batas bawah kasar. Karena itu, temuan di bawah juga dicek dengan porsi di 520 label.

### 3. Temuan untuk penjual

Semua porsi dihitung di antara ulasan negatif, dengan selang kepercayaan Wilson 95%. Kelompok kategori yang dipakai:
- **Elektronik:** Gaming, Camera, Electronics, Computers and Laptops, Phones and Tablets. Ada 514 ulasan negatif, 100 di antaranya berlabel.
- **Fashion:** Women's, Men's, Kids and Baby, Muslim Fashion. Ada 400 ulasan negatif, 80 di antaranya berlabel.

1. **Keluhan lebih sering soal barang daripada soal layanan.**
   - Di 520 ulasan berlabel, 79% (76–82%) menyebut masalah barang: rusak, kualitas buruk, salah kirim, tidak sesuai deskripsi, atau tidak lengkap.
   - Hanya 35% (31–39%) yang menyebut pengiriman, kemasan, atau pelayanan penjual.
   - Tagger memberi pola yang sama: 68% vs 34%.
   - *Artinya untuk penjual:* mengecek barang sebelum dikirim (fungsi, varian, kelengkapan) menyentuh lebih banyak keluhan daripada mempercepat pengiriman.
2. **Elektronik paling sering rusak atau tidak berfungsi.**
   - Elektronik 48% (44–53%), fashion 15% (12–19%).
   - Di label: 52% vs 12%.
   - Keluhan elektronik sering ditutup dengan saran "dicek dulu sebelum dikirim".
   - *Artinya untuk penjual elektronik:* tes fungsi setiap unit sebelum dikemas, dan simpan bukti tesnya.
3. **Fashion paling sering salah kirim, kualitasnya buruk, atau tidak sesuai deskripsi.**
   - Salah kirim 25% (21–29%) vs elektronik 4% (2–5%).
   - Kualitas buruk 39% (34–44%) vs 28% (24–32%).
   - Tidak sesuai deskripsi 20% (17–24%) vs 8% (6–10%).
   - Salah kirimnya kebanyakan warna atau ukuran yang tertukar.
   - *Artinya untuk penjual fashion:* cocokkan warna dan ukuran dengan catatan pesanan sebelum dikemas, konfirmasi ke pembeli kalau stok varian habis, dan tampilkan tabel ukuran serta foto bahan yang jujur.
4. **Keluhan pelayanan biasanya menyusul masalah barang.**
   - Pelayanan penjual muncul di 21% (20–23%) ulasan negatif.
   - Di label, 68 dari 107 keluhan pelayanan (64%; 54–72%) datang bersama masalah barang. Isinya umumnya komplain, retur, atau garansi yang tidak ditanggapi atau dipersulit.
   - *Artinya untuk penjual:* respons cepat dan retur yang mudah mencegah satu barang bermasalah berubah menjadi ulasan tentang toko.
5. **Kemasan tambahan berbayar sering tidak dipenuhi.**
   - Di kategori Other Products, keluhan kemasan mencapai 26% (19–35%), tertinggi di semua kategori.
   - Di sampel berlabelnya, 8 dari 20 ulasan negatif (22–61%) mengeluhkan bubble wrap atau kardus tambahan yang sudah dibayar atau diminta, tapi tidak diberikan.
   - Angka ini berasal dari sampel kecil.
   - *Artinya untuk penjual:* jadikan pesanan kemasan tambahan bagian dari daftar cek saat mengemas.

Porsi lengkap per kategori ada di `reports/complaint_shares.csv` dan di aplikasi.

## Keterbatasan

- **Label keluhan dibuat oleh AI, bukan manusia.**
  - Atas keputusan Faiz, 520 label dibuat oleh AI (Devin) dengan panduan di `docs/TAKSONOMI-KELUHAN.md`. Pelabel kedua juga AI, yang tidak melihat label pertama.
  - Kesepakatan yang tinggi belum tentu berarti label itu sama dengan penilaian manusia, karena dua AI bisa punya bias yang sama.
  - Jadi angka ketepatan tagger berarti kecocokan dengan label AI.
- **Porsi keluhan per kategori berasal dari tagger** (micro F1 0,68), yang cenderung meremehkan.
  - Selang kepercayaan Wilson hanya mencakup ketidakpastian jumlah sampel (98–118 ulasan negatif per kategori), bukan kesalahan tagger.
- **Pemilihan tagger memakai porsi test** (dua kandidat), jadi skor pemenangnya sedikit optimistis.
- **Urutan "aturan dulu, baru skor" tidak terbukti di riwayat Git.** Aturan memilih IndoBERT dan aturan memilih tagger ditulis sebelum skornya dilihat, tetapi di-commit bersama hasilnya (`e45dec0`, `105bbda`). Riwayat Git tidak bisa membuktikan urutan itu.
- **Sampel tidak acak.** Jumlah ulasan per kategori diatur penyusun dataset, jadi hasilnya bukan prevalensi keluhan di seluruh Tokopedia.
- **Aplikasi memakai TF-IDF untuk sentimen**, bukan IndoBERT. Model IndoBERT 498,5 MB, melebihi batas 100 MB per file GitHub, sehingga tidak bisa ikut di repo yang dipakai Streamlit Community Cloud.

## Struktur folder

```
.
├── README.md / README.en.md
├── requirements.txt        untuk laptop dan Streamlit Cloud
├── requirements-gpu.txt    tambahan untuk IndoBERT (GPU)
├── docs/
│   ├── RENCANA.md          rencana kerja 4 minggu + checklist
│   ├── SUMBER-DATA.md      karakteristik dan keterbatasan data
│   └── TAKSONOMI-KELUHAN.md  definisi jenis keluhan + panduan melabel
├── data/
│   ├── raw/                file asli (tidak di-commit, unduh ulang dengan src.download)
│   ├── processed/          data bersih (tidak di-commit)
│   ├── splits/splits.csv   pembagian train/val/test (di-commit, jangan dibuat ulang)
│   └── labels/             label jenis keluhan (to_label.csv) dan cek konsistensi (check_labels.csv)
├── src/                    kode
├── app/                    aplikasi Streamlit
├── models/                 hanya model kecil yang dipakai aplikasi yang di-commit
├── notebooks/              eksplorasi dan analisis kesalahan
└── reports/                metrik, prediksi, porsi keluhan
```

## Cara menjalankan (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv     # Python 3.12; pilih versi yang sama saat deploy ke Streamlit Cloud
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.download      # unduh PRDECT-ID + cek hash
python -m src.data          # data/processed/reviews.csv
python -m src.baseline      # baseline + TF-IDF -> reports/metrics.csv, models/sentiment_tfidf.joblib
python -m src.complaints    # tagger keluhan + porsi per kategori -> reports/
streamlit run app/streamlit_app.py
```

`data/splits/splits.csv` dan label di `data/labels/` sudah tersedia. Jangan jalankan ulang `src.split`. `src.label_sample` tidak akan menimpa label yang sudah ada.

IndoBERT butuh GPU NVIDIA dan environment terpisah. Cara menjalankannya di Kaggle/Colab ada di docstring `src/train_indobert.py`.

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

## Sumber data

Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks. *Data in Brief*, 44, 108554. https://doi.org/10.1016/j.dib.2022.108554
