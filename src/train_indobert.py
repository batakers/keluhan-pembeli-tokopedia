"""Fine-tuning IndoBERT untuk klasifikasi sentimen. Dijalankan di GPU gratis (Kaggle Notebooks
atau Google Colab), BUKAN di laptop: di CPU prosesnya bisa memakan waktu berjam-jam.

Status: kerangka. Diisi di Minggu 2 (lihat docs/RENCANA.md).

Rencana:
1. Unggah data/processed/reviews.csv dan data/splits/splits.csv ke Kaggle/Colab
   (atau clone repo GitHub-nya), lalu install requirements-gpu.txt.
2. Model awal: indobenchmark/indobert-base-p1 dari Hugging Face.
3. Latih di split `train`, pilih jumlah epoch dan learning rate memakai split `val`.
   Catat pengaturan yang dicoba, termasuk yang gagal.
4. Simpan prediksi untuk split `val` dan `test` ke reports/predictions_indobert.csv
   (kolom: review_id, split, pred). Evaluasi dilakukan di laptop memakai src/evaluate.py,
   supaya metriknya dihitung dengan cara yang sama persis dengan baseline.
5. Catat juga biaya: lama training, ukuran model, dan waktu prediksi per ulasan di CPU.
   Ini menentukan model mana yang masuk akal dipakai di aplikasi.

Pembanding yang jujur: penelitian lain pada ulasan Tokopedia menemukan Linear SVM dengan TF-IDF
bisa mengalahkan IndoBERT. Jangan berasumsi model besar pasti menang; biarkan data val yang
memutuskan.
"""
from __future__ import annotations

MODEL_NAME = "indobenchmark/indobert-base-p1"


def main() -> None:
    raise NotImplementedError("Minggu 2: jalankan di Kaggle/Colab (lihat docstring dan docs/RENCANA.md).")


if __name__ == "__main__":
    main()
