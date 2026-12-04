# Taksonomi Keluhan (draf)

Draf ini dibuat dari membaca sekilas beberapa ulasan negatif. **Sebelum melabel**, baca dulu sekitar 100 ulasan negatif acak, lalu revisi daftar ini (tambah, gabung, atau hapus jenis keluhan). Setelah mulai melabel, jangan ubah definisi lagi; kalau terpaksa, label ulang yang sudah selesai.

Kunci (kolom di `data/labels/to_label.csv`) harus sama dengan daftar `ASPECTS` di `src/label_sample.py`.

| Kunci | Jenis keluhan | Definisi | Contoh |
|---|---|---|---|
| `damaged` | Rusak / tidak berfungsi | Barang rusak, pecah, cacat, atau tidak berfungsi sejak diterima | "nggak bisa jalan kereta nya", "datang sudah pecah" |
| `not_as_described` | Tidak sesuai | Berbeda dari deskripsi, foto, atau pesanan: warna, ukuran, varian, tipe, atau barang yang salah | "ga sesuai permintaan", "warnanya beda dari foto" |
| `poor_quality` | Kualitas buruk | Barang sampai dalam keadaan baik, tapi kualitasnya rendah, cepat rusak, tidak efektif, atau diduga palsu | "Barang cuma bs dipakai seminggu", "kutu msih hidup" |
| `incomplete` | Tidak lengkap | Jumlah kurang, bagian atau aksesori hilang, atau barang tidak dikirim sebagian | "aksesorisnya tidak ada" |
| `shipping` | Pengiriman | Lama, tidak dikirim, salah alamat, hilang, atau masalah kurir | "barangnya ga dikirim sampai hari ini" |
| `packaging` | Kemasan | Kemasan tipis, tidak aman, atau rusak | "packing kurang aman" |
| `seller_service` | Pelayanan penjual | Penjual lambat atau tidak merespons, komplain diabaikan, refund/retur dipersulit, penjual tidak ramah | "komplain tidak direspon" |
| `price_value` | Harga tidak sepadan | Merasa rugi atau terlalu mahal untuk kualitasnya | "uang melayang" |
| `vague` | Tidak spesifik | Negatif tanpa alasan yang bisa dikenali | "jelek", "kecewa", "mengecewakan" |
| `other` | Lainnya | Alasan jelas, tapi tidak cocok dengan jenis mana pun di atas. Tulis alasannya di kolom `note` | |

## Panduan melabel

- Isi `1` di setiap jenis keluhan yang disebut dalam ulasan. Biarkan kosong kalau tidak disebut.
- Satu ulasan boleh punya lebih dari satu jenis keluhan (misalnya rusak **dan** penjual tidak merespons).
- Beri label berdasarkan **apa yang tertulis**, bukan tebakan. "Barang jelek" tanpa penjelasan → `vague`, bukan `poor_quality`.
- `damaged` vs `poor_quality`: rusak saat **diterima** → `damaged`; rusak **setelah dipakai** atau memang tidak efektif → `poor_quality`.
- Kalau ragu, tulis alasannya di kolom `note`. Catatan ini berguna untuk merevisi definisi dan untuk bahan cerita di README.
- Lakukan dalam beberapa sesi pendek (misalnya 100 ulasan per sesi). Melabel saat lelah membuat label tidak konsisten.

## Cek konsistensi (dianjurkan)

Setelah semua selesai, label ulang 50 ulasan acak tanpa melihat label pertama, minimal beberapa hari kemudian. Hitung seberapa sering kedua label sama per jenis keluhan. Kalau satu jenis sering berbeda, definisinya kurang jelas: perbaiki dan tulis di README.
