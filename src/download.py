"""Unduh dataset PRDECT-ID ke data/raw/prdect_id.csv dan cocokkan hash-nya.

Jalankan dari root proyek:  python -m src.download
"""
from __future__ import annotations

import hashlib
import urllib.request

from src.config import DATA_RAW, DATASET_SHA256, DATASET_URL, RAW_FILE


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw() -> None:
    """Unduh dataset mentah kalau belum ada atau hash-nya tidak cocok."""
    if RAW_FILE.exists() and sha256_of(RAW_FILE) == DATASET_SHA256:
        print(f"Sudah ada dan cocok: {RAW_FILE}")
        return

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    tmp = RAW_FILE.with_suffix(".part")
    print(f"Mengunduh {DATASET_URL}")
    urllib.request.urlretrieve(DATASET_URL, tmp)

    actual = sha256_of(tmp)
    if actual != DATASET_SHA256:
        tmp.unlink()
        raise RuntimeError(
            "Isi file di sumber berbeda dari versi yang dipakai proyek ini "
            f"(sha256 {actual}). Periksa dulu perubahannya sebelum memperbarui DATASET_SHA256."
        )
    tmp.replace(RAW_FILE)
    print(f"Tersimpan: {RAW_FILE} (sha256 cocok)")


def main() -> None:
    download_raw()


if __name__ == "__main__":
    main()
