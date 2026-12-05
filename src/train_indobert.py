"""Fine-tuning IndoBERT untuk klasifikasi sentimen. Butuh GPU: GPU laptop (hasil di README memakai
RTX 5070, lihat requirements-gpu.txt) atau GPU gratis Kaggle/Colab. Jangan di CPU: prosesnya bisa
memakan waktu berjam-jam.

Yang dilakukan skrip ini:
1. Memuat data lewat load_splits() (split dikunci di data/splits/splits.csv, dibawa oleh repo).
2. Teks masukan = clean_text(review), preprocessing yang sama dengan TF-IDF supaya adil.
   Hanya kolom `review` yang jadi fitur (bukan customer_rating atau emotion).
3. Melatih indobenchmark/indobert-base-p1 di split `train` saja, mengevaluasi `val` tiap epoch
   (macro F1), lalu memakai epoch terbaik menurut `val`.
4. Menulis prediksi `val` dan `test` ke reports/predictions_{run_name}_{val,test}.csv
   (kolom: review_id, split, pred). Skrip ini TIDAK menghitung metrik di `test`; penilaian
   dilakukan di laptop lewat src/score_predictions.py.
5. Mencatat biaya di reports/{run_name}_run.json: lama training, ukuran model, latensi CPU per
   ulasan, dan semua pengaturan. Ini menentukan model mana yang masuk akal dipakai di aplikasi.

Cara menjalankan di Kaggle:
  1. Buat Notebook baru. Settings: Accelerator = GPU (T4/P100), Internet = On.
  2. Jalankan sel-sel berikut satu per satu.
Cara menjalankan di Colab:
  1. Buat notebook baru. Runtime > Change runtime type > GPU.
  2. Jalankan sel-sel yang sama.

Sel notebook:
  !git clone https://github.com/batakers/keluhan-pembeli-tokopedia.git
  %cd keluhan-pembeli-tokopedia
  !pip install -q -r requirements-gpu.txt
  !python -m src.download
  !python -m src.data
  !python -m src.train_indobert

Catatan: src.download mencocokkan hash SHA-256 dataset, jadi Kaggle/Colab dijamin memakai data
yang sama dengan laptop. File splits.csv datang dari repo (sudah di-commit), tidak dibuat ulang.

Setelah selesai, unduh 3 file ini dari folder reports/ di Kaggle/Colab ke folder reports/ lokal:
  - predictions_indobert_val.csv
  - predictions_indobert_test.csv
  - indobert_run.json
Lalu nilai di laptop:
  python -m src.score_predictions reports/predictions_indobert_val.csv --model indobert

Uji cepat tanpa GPU (hanya memastikan skrip jalan, hasilnya tidak berarti):
  python -m src.train_indobert --smoke

Percobaan tambahan (opsional): ganti learning rate dengan nama run berbeda, misalnya
  !python -m src.train_indobert --lr 3e-5 --run-name indobert_lr3e5
Catat SETIAP pengaturan yang dicoba, termasuk yang gagal. Pilih pengaturan memakai `val` saja.

Pembanding yang jujur: penelitian lain pada ulasan Tokopedia menemukan Linear SVM dengan TF-IDF
bisa mengalahkan IndoBERT. Jangan berasumsi model besar pasti menang; biarkan data val yang
memutuskan.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.split import load_splits
from src.text import clean_text

MODEL_NAME = "indobenchmark/indobert-base-p1"
LABEL2ID = {"negative": 0, "positive": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
SMOKE_RUN_NAME = "indobert_smoke"
LATENCY_WARMUP = 5


class ReviewDataset(Dataset):
    """Dataset torch sederhana: teks sudah di-tokenisasi, padding dilakukan per batch oleh collator."""

    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item = {key: values[idx] for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning IndoBERT untuk sentimen.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--run-name", default="indobert")
    parser.add_argument("--smoke", action="store_true", help="uji cepat: data kecil, 1 epoch")
    return parser.parse_args()


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0))}


def measure_cpu_latency(model, tokenizer, texts: list[str], max_length: int) -> dict:
    """Waktu prediksi satu ulasan mentah per kali di CPU (batch 1), dalam milidetik.

    Termasuk clean_text() dan tokenisasi, sama seperti waktu TF-IDF di reports/model_costs.csv.
    """
    model.to("cpu")
    model.eval()
    timings = []
    with torch.no_grad():
        for i, text in enumerate(texts):
            start = time.perf_counter()
            inputs = tokenizer(clean_text(text), truncation=True, max_length=max_length, return_tensors="pt")
            model(**inputs)
            elapsed = time.perf_counter() - start
            if i >= LATENCY_WARMUP:
                timings.append(elapsed * 1000)
    return {
        "cpu_latency_ms_median": round(statistics.median(timings), 2),
        "cpu_latency_n": len(timings),
        "torch_num_threads": torch.get_num_threads(),
    }


def dir_size_mb(path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)


def write_predictions(trainer, dataset, frame: pd.DataFrame, split: str, run_name: str) -> None:
    logits = trainer.predict(dataset).predictions
    out = pd.DataFrame(
        {
            "review_id": frame["review_id"].to_numpy(),
            "split": split,
            "pred": [ID2LABEL[i] for i in np.argmax(logits, axis=-1)],
        }
    )
    path = REPORTS_DIR / f"predictions_{run_name}_{split}.csv"
    out.to_csv(path, index=False)
    print(f"Tersimpan: {path} ({len(out)} baris)")


def main() -> None:
    args = parse_args()
    run_name = SMOKE_RUN_NAME if args.smoke else args.run_name
    set_seed(RANDOM_STATE)

    df = load_splits()
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    if args.smoke:
        train_df, val_df, test_df = train_df.head(64), val_df.head(32), test_df.head(32)
        args.epochs = 1

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def prepare(frame: pd.DataFrame, with_labels: bool) -> tuple[ReviewDataset, list[str]]:
        texts = [clean_text(t) for t in frame["review"]]
        encodings = tokenizer(texts, truncation=True, max_length=args.max_length)
        labels = frame["sentiment"].map(LABEL2ID).tolist() if with_labels else None
        return ReviewDataset(encodings, labels), texts

    train_ds, train_texts = prepare(train_df, with_labels=True)
    val_ds, _ = prepare(val_df, with_labels=True)
    val_pred_ds, _ = prepare(val_df, with_labels=False)
    test_pred_ds, _ = prepare(test_df, with_labels=False)

    full_lengths = [len(ids) for ids in tokenizer(train_texts)["input_ids"]]
    truncated_share = float(np.mean([n > args.max_length for n in full_lengths]))

    config = AutoConfig.from_pretrained(args.model_name)
    config.num_labels = len(ID2LABEL)
    config.id2label = dict(ID2LABEL)
    config.label2id = dict(LABEL2ID)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=config)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR / f"{run_name}_checkpoints"),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=0.1,  # float < 1 = rasio dari total langkah (setara warmup_ratio=0.1)
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=RANDOM_STATE,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    start = time.perf_counter()
    trainer.train()
    train_seconds = round(time.perf_counter() - start, 1)

    write_predictions(trainer, val_pred_ds, val_df, "val", run_name)
    write_predictions(trainer, test_pred_ds, test_df, "test", run_name)

    model_dir = MODELS_DIR / run_name
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    eval_logs = [log for log in trainer.state.log_history if "eval_macro_f1" in log]
    best_epoch = next(
        (log["epoch"] for log in eval_logs if log["step"] == trainer.state.best_global_step), None
    )
    latency_n = 20 if args.smoke else 200
    latency = measure_cpu_latency(
        trainer.model, tokenizer, val_df["review"].tolist()[: latency_n + LATENCY_WARMUP], args.max_length
    )

    run_info = {
        "run_name": run_name,
        "smoke": args.smoke,
        "model_name": args.model_name,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "seed": RANDOM_STATE,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "val_macro_f1_per_epoch": {round(log["epoch"]): round(log["eval_macro_f1"], 4) for log in eval_logs},
        "train_truncated_share": round(truncated_share, 4),
        "model_mb": dir_size_mb(model_dir),
        **latency,
    }
    run_path = REPORTS_DIR / f"{run_name}_run.json"
    run_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(json.dumps(run_info, indent=2))
    print(f"Tersimpan: {run_path}")


if __name__ == "__main__":
    main()
