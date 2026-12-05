# Taksonomi Keluhan (versi 2)

Direvisi setelah membaca 100 ulasan negatif acak dari split train (`notebooks/01_eksplorasi.ipynb` bagian 6, file `data/interim/negative_sample_100.csv`). Lihat "Riwayat revisi" di bawah. Setelah mulai melabel, jangan ubah definisi lagi; kalau terpaksa, label ulang yang sudah selesai.

Kunci (kolom di `data/labels/to_label.csv`) harus sama dengan daftar `ASPECTS` di `src/label_sample.py`.

**Siapa yang melabel:** atas keputusan Faiz (5 Des 2026), 520 label dibuat oleh AI (Devin) dengan panduan di bawah, lalu dicek oleh pelabel AI kedua yang tidak melihat label pertama (100 ulasan, `data/labels/check_labels.csv`). Versi 2 ini dipakai apa adanya tanpa revisi dari Faiz.

| Kunci | Jenis keluhan | Definisi | Contoh |
|---|---|---|---|
| `damaged` | Rusak / tidak berfungsi | Barang rusak, pecah, penyok, cacat, atau tidak berfungsi saat diterima. Termasuk cacat pada barang itu sendiri (bagian putus atau tidak terpasang) | "tombol RT tidak berfungsi", "ujung hardcover pada penyok", "laptop nya ga mau nyala" |
| `wrong_item` | Salah kirim | Barang yang dikirim berbeda dari yang **dipesan atau diminta**: varian, warna, ukuran, tipe, atau barang lain sama sekali | "Minta nomer 32 dan 35 malah dikasih 33 dan 36", "Mesan hijau dikasih abu abu" |
| `not_as_described` | Tidak sesuai deskripsi | Barang sesuai pesanan, tapi berbeda dari **deskripsi, foto, atau klaim** di halaman produk, termasuk tidak cocok untuk perangkat yang disebut di deskripsi | "deskripsi warna kurang sesuai", "dideskripsi 7 inch bisa eh ternyata ... ga muat" |
| `poor_quality` | Kualitas buruk | Barang sampai dalam keadaan baik, tapi kualitasnya rendah, cepat rusak setelah dipakai, tidak efektif, lebih buruk dari pembelian sebelumnya, atau diduga palsu | "baru satu hari sudah mampet", "raknya letoy bgt", "Barang cuma bs dipakai seminggu" |
| `incomplete` | Tidak lengkap | Jumlah kurang, sebagian barang dalam pesanan tidak ada, atau bonus/aksesori yang dijanjikan tidak ada di paket | "Order 25 pcs, terkirim hanya 24 pcs", "katanya dpat gratis 10pc masker padahl Gak ada!" |
| `shipping` | Pengiriman | Pesanan lambat diproses atau dikirim, lama di jalan, tidak pernah dikirim atau tidak sampai, resi tidak valid, salah alamat, hilang, atau masalah kurir | "Pengiriman Lama!", "barang tidak dikirim, dikasih resi kosong" |
| `packaging` | Kemasan | Kemasan tipis, tidak aman, atau rusak, termasuk kardus/kotak produk penyok atau robek | "packing kurang aman", "paket datang kardus penyok & robek" |
| `seller_service` | Pelayanan penjual | Penjual lambat atau tidak merespons, komplain diabaikan, refund/retur/tukar ditolak atau dipersulit, ongkir retur dibebankan ke pembeli, pembatalan dipersulit, info stok tidak benar, permintaan atau janji tidak dipenuhi, penjual tidak sopan | "komplain tidak direspon", "dikirim 38, tuker ga boleh", "Sellernya sombong dan gak sopan!" |
| `price_value` | Harga tidak sepadan | Merasa rugi atau terlalu mahal untuk kualitasnya | "uang melayang", "overpriced untuk plastik seperti itu" |
| `vague` | Tidak spesifik | Negatif tanpa alasan yang bisa dikenali. Hanya dipakai kalau tidak ada jenis lain yang terisi | "jelek", "kecewa", "mengecewakan" |
| `other` | Lainnya | Alasan jelas, tapi tidak cocok dengan jenis mana pun di atas, misalnya efek samping (alergi, gatal) atau kedaluwarsa. Tulis alasannya di kolom `note` | "Setelah pake masker nya kulit merasa alergi" |

## Panduan melabel

- Isi `1` di setiap jenis keluhan yang disebut dalam ulasan. Biarkan kosong kalau tidak disebut.
- Satu ulasan boleh punya lebih dari satu jenis keluhan (misalnya rusak **dan** penjual tidak merespons).
- Beri label berdasarkan **apa yang tertulis**, bukan tebakan. "Barang jelek" atau "kecewa" tanpa penjelasan → `vague`. Kalau aspeknya disebut ("kualitas kurang", "bahannya ga enak") → `poor_quality`.
- Ulasan campuran (sering di bintang 3): beri label hanya pada keluhannya. Pujian seperti "packing aman" bukan keluhan `packaging`.
- `damaged` vs `poor_quality`: rusak saat **diterima** → `damaged`; rusak **setelah dipakai** atau memang tidak efektif → `poor_quality`. Kalau tidak jelas kapan rusaknya → `damaged`.
- `damaged` vs `incomplete`: bagian yang menempel pada barang hilang atau putus (masker tanpa tali, tutup paku tidak ada) → `damaged`. Barang, item, atau bonus terpisah yang tidak ada di paket → `incomplete`.
- `wrong_item` vs `not_as_described`: lihat patokannya. Dibandingkan dengan **pesanan atau permintaan** pembeli → `wrong_item`. Dibandingkan dengan **deskripsi atau foto** → `not_as_described`. "Tidak sesuai" tanpa patokan → `not_as_described`.
- `packaging` dan `damaged`: kalau pembeli menyalahkan kemasan atas kerusakan barang, isi keduanya. Kalau hanya kardus/kotak yang penyok dan barangnya baik → `packaging` saja.
- Pesanan tidak dikirim, termasuk karena stok kosong → `shipping`. Kalau penjual juga tidak memberi kabar atau info stoknya keliru → tambah `seller_service`.
- Saran untuk penjual ("di tes dulu sebelum kirim") bukan jenis keluhan tersendiri. Beri label pada keluhan yang mendasarinya.
- "??" di teks kemungkinan besar emoji yang hilang, bukan tanda tanya (lihat `docs/SUMBER-DATA.md`).
- Kalau ragu, tulis alasannya di kolom `note`. Catatan ini berguna untuk merevisi definisi dan untuk bahan cerita di README.
- Lakukan dalam beberapa sesi pendek (misalnya 100 ulasan per sesi). Melabel saat lelah membuat label tidak konsisten.

## Cek konsistensi (dianjurkan)

Setelah semua selesai, label ulang 50 ulasan acak tanpa melihat label pertama, minimal beberapa hari kemudian. Hitung seberapa sering kedua label sama per jenis keluhan. Kalau satu jenis sering berbeda, definisinya kurang jelas: perbaiki dan tulis di README.

## Riwayat revisi

**Versi 1:** draf dari membaca sekilas beberapa ulasan negatif.

**Versi 2:** setelah membaca 100 ulasan negatif acak dari train.
1. `not_as_described` dipecah menjadi `wrong_item` dan `not_as_described`. Alasannya, sebagian besar keluhan "tidak sesuai" di 100 ulasan itu ternyata salah kirim (warna, ukuran, atau varian berbeda dari pesanan), bukan halaman produk yang menyesatkan. Untuk penjual, tindakannya berbeda: salah kirim diperbaiki dengan mengecek pesanan sebelum dikemas, sedangkan tidak sesuai deskripsi diperbaiki dengan membenahi foto dan deskripsi. Risikonya, `not_as_described` menjadi kelas kecil, sehingga angka ketepatan tagger untuk kelas itu akan punya selang kepercayaan lebar.
2. Batas antar-jenis diperjelas di panduan melabel, karena kasus ini sering muncul: kapan barang rusak, kemasan vs kerusakan, pesanan tidak dikirim, dan ulasan campuran.
3. Yang sengaja **tidak** dijadikan jenis baru: efek samping, ketidakcocokan dengan perangkat, dan stok kosong. Masing-masing jarang muncul, jadi dimasukkan ke jenis yang sudah ada atau `other` dengan catatan. Tujuannya supaya jumlah jenis keluhan tidak terlalu banyak untuk 520 label.
