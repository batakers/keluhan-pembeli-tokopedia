"""Lokasi folder dan konstanta proyek."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_LABELS = ROOT / "data" / "labels"
DATA_SPLITS = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset PRDECT-ID (Sutoyo dkk., 2022). Unduh dari repo GitHub resmi penulisnya.
# Hash dikunci supaya ketahuan kalau isi file di sumber berubah.
DATASET_URL = (
    "https://raw.githubusercontent.com/rhiosutoyo/PRDECT-ID/main/Dataset/PRDECT-ID%20Dataset.csv"
)
DATASET_SHA256 = "73d0d5b11beb312ed286a30f5e972d574606227cc98b41a0324140bba5c7e348"
RAW_FILE = DATA_RAW / "prdect_id.csv"

CLEAN_FILE = DATA_PROCESSED / "reviews.csv"
SPLITS_FILE = DATA_SPLITS / "splits.csv"
METRICS_FILE = REPORTS_DIR / "metrics.csv"

RANDOM_STATE = 42
