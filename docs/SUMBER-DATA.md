# Sumber dan Karakteristik Data

## PRDECT-ID

- **Isi:** 5.400 ulasan produk Tokopedia berbahasa Indonesia dari 29 kategori, 1.308 produk. Setiap ulasan punya label sentimen (Positive/Negative) dan satu emosi (Anger, Fear, Happy, Love, Sadness). Emosi dilabeli mengikuti kriteria dari ahli psikologi klinis.
- **Kolom asli:** Category, Product Name, Location, Price, Overall Rating, Number Sold, Total Review, Customer Rating, Customer Review, Sentiment, Emotion.
- **Sumber yang dipakai:** repo GitHub resmi penulis (`rhiosutoyo/PRDECT-ID`), file `Dataset/PRDECT-ID Dataset.csv`, sha256 `73d0d5b1...7e348` (dikunci di `src/config.py`). Juga tersedia di Mendeley Data (DOI 10.17632/574v66hf2v.1).
- **Lisensi:** CC BY 4.0 di Mendeley Data, MIT di repo GitHub. Wajib mencantumkan sitasi paper (lihat README).
- **Salinan lain:** ada unggahan ulang di Kaggle dan Hugging Face oleh pihak lain. Paper lain melaporkan distribusi emosi yang berbeda dari file GitHub ini, jadi salinan bisa berbeda versi. Pakai sumber resmi saja.

## Hasil pemeriksaan awal (5 Des 2026, sebelum pembersihan)

| Hal | Temuan |
|---|---|
| Ukuran | 5.400 baris, 11 kolom, tidak ada sel kosong |
| Sentimen | Negative 2.821, Positive 2.579 |
| Emosi | Happy 1.770, Sadness 1.202, Fear 920, Love 809, Anger 699 |
| Emosi vs sentimen | Anger/Fear/Sadness selalu negatif; Happy/Love selalu positif |
| Panjang ulasan | median 12 kata (10% terpendek ≤ 4 kata, terpanjang 184 kata) |
| Duplikat | 95 baris dengan teks ulasan persis sama (83 teks unik), label selalu sama; 28 teks muncul di lebih dari satu produk (mis. "jelek", "kecewa") |
| Ulasan per produk | median 3, maksimum 25 |

### Rating hampir menentukan sentimen

| Bintang | Negative | Positive |
|---|---|---|
| 1 | 1.832 | 0 |
| 2 | 561 | 0 |
| 3 | 405 | 57 |
| 4 | 18 | 377 |
| 5 | 5 | 2.145 |

Akibatnya: **jangan pakai `customer_rating` sebagai fitur** model sentimen (data leakage). Rating hanya boleh dipakai untuk analisis, misalnya melihat ulasan bintang 3 yang paling ambigu.

### Sampel dibuat seimbang, bukan acak

Setiap kategori berisi tepat 200 ulasan, dan hampir semuanya punya tepat 100 atau 120 ulasan negatif (Camera 101), kecuali 3 kategori di bawah. Artinya pembuat dataset sengaja menyeimbangkan sentimen.

Akibatnya:
- **Jangan** menyimpulkan "X% ulasan di kategori Y negatif". Angka itu ditentukan oleh cara sampling, bukan oleh kenyataan di Tokopedia (di dunia nyata mayoritas ulasan bintang 5).
- **Boleh** membandingkan **jenis** keluhan di antara ulasan negatif, misalnya "di antara ulasan negatif kategori Elektronik, berapa persen soal barang rusak". Tetap sebutkan bahwa sampelnya terbatas.

### Kategori tanpa ulasan negatif

Property (40 ulasan), Tour and Travel (80), dan Precious Metal (80) tidak punya ulasan negatif sama sekali. Ketiganya tidak ikut analisis keluhan, jadi analisis keluhan mencakup **26 kategori**, masing-masing sekitar 100–120 ulasan negatif.

### Emoji hilang dan karakter rusak (ditemukan saat eksplorasi Minggu 1)

Emoji asli tidak ada di data ini. Kerusakannya sudah terjadi di file sumber, bukan karena cara kita membaca file:
- 82 ulasan (data bersih) memuat karakter pengganti `\ufffd`. Byte-nya (`EF BF BD`, 161 kali) ada di file asli. Dari konteksnya, karakter ini menggantikan emoji atau angka kecil "²" untuk pengulangan kata ("berhari²").
- 751 ulasan memuat deretan "??". Di train, panjang deret tanda tanya hampir selalu genap (644 genap, 19 ganjil), cocok dengan satu emoji yang menjadi "??". Deret ini muncul di 22,8% ulasan positif train dan 7,3% ulasan negatif.

Akibatnya: "??" adalah sinyal sentimen yang hanya ada di data ini. Di aplikasi, pengguna mengetik emoji asli. Saat membersihkan teks, perlakukan "??", `\ufffd`, dan emoji asli dengan cara yang sama (lihat `notebooks/01_eksplorasi.ipynb`).

## Setelah pembersihan dan pembagian (`src.data`, `src.split`)

- Duplikat teks dibuang (yang pertama disimpan): sisa **5.305 ulasan** (negative 2.752, positive 2.553).
- Pembagian per produk, berstrata emosi: **train 3.714, val 530, test 1.061**. Tidak ada produk yang muncul di lebih dari satu bagian.

## Data lanjutan (opsional, setelah proyek inti selesai)

Dataset "Tokopedia Product Reviews 2025" di Kaggle lebih besar dan punya 3 kelas (positif, netral, negatif) dengan ketidakseimbangan kelas yang parah. Paper arXiv 2605.03439 memakainya dan menemukan Linear SVM dengan TF-IDF mengalahkan IndoBERT. Bisa dipakai untuk menguji apakah model dari PRDECT-ID tetap bekerja di data lain. Unduhan dari Kaggle butuh akun.
