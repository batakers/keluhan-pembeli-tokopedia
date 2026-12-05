# Tokopedia Buyer Complaints: Sentiment and Complaint-Type Analysis

[Versi Bahasa Indonesia](README.md)

An NLP project on 5,305 Tokopedia product reviews (the PRDECT-ID dataset). It has two goals: predict review sentiment from the text alone, and find out which complaint types appear most often in each product category.

**Summary of results**
- **Sentiment:** IndoBERT reaches a macro F1 of **0.983** (0.975–0.991) on the test data. On val, IndoBERT beats the best TF-IDF model, and the gap is meaningful: +0.019 (0.006–0.034). The trade-off is that the IndoBERT model is about 700× larger and about 65–85× slower on CPU.
- **Complaint types:** buyer complaints are more about **the product itself** than about service. Product problems appear in 79% of labeled negative reviews, while shipping, packaging, or seller problems appear in 35%.
- **The pattern differs by category.** In electronics, the main complaint is that the item is broken or not working (48%). In fashion, the complaints are wrong item sent (25%), poor quality (39%), and item not as described (20%).
- **App:** https://keluhan-pembeli-tokopedia.streamlit.app (or run it locally: `streamlit run app/streamlit_app.py`).

## Problem

Online sellers need to know **what** disappoints buyers, not only **how many** reviews are negative. This project answers:

1. How well can review sentiment be predicted from the text alone? Is a large model (IndoBERT) really better than a simple one (TF-IDF)?
2. Which complaint types appear most often (broken item, not as described, shipping, seller service, and so on)?
3. Do complaint types differ across product categories?

## Data and its limitations

- **PRDECT-ID** (Sutoyo et al., 2022): 5,400 Indonesian-language Tokopedia reviews from 29 categories, with sentiment and emotion labels. The data is downloaded from the authors' official repo, then its hash is checked (`python -m src.download`). After removing 95 duplicate texts, **5,305 reviews** remain: 2,752 negative and 2,553 positive.
- **Star rating almost determines sentiment.** The rule "stars ≥ 4 means positive", without reading the text at all, already reaches a macro F1 of 0.986 on train. For this reason the models are given only the **review text**; rating and emotion are not used as features.
- **The sample is deliberately structured.** The number of reviews per category, including how many are negative and positive, was set by the dataset authors. As a result, the sentiment proportions per category are **not** a picture of Tokopedia, and three categories (Property, Tour and Travel, Precious Metal) have no negative reviews at all. The complaint analysis is therefore computed as a share **among negative reviews**.
- **Duplicate texts** appear in several products. If left in, the same text could end up in train and test at once.
- **Emoji are already corrupted at the source**, turned into `??` or the `\ufffd` character, and appear far more often in positive reviews. All of them are replaced with a single token so the model does not learn a shortcut from that pattern.
- **The data split is locked** in `data/splits/splits.csv`: train 3,714, val 530, test 1,061. The split is **per product**, so reviews of the same product cannot be in train and test at once.

Full details: [`docs/SUMBER-DATA.md`](docs/SUMBER-DATA.md).

## Approach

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

**Sentiment**
1. The simplest comparison model predicts the most frequent class (val macro F1 0.342).
2. TF-IDF is tried with word and character features, each with Logistic Regression, Linear SVM, and Naive Bayes. Hyperparameters are chosen with per-product cross-validation on train.
3. IndoBERT (`indobenchmark/indobert-base-p1`) is tried with three learning rates.
4. The final model is chosen on val, using a rule written before the IndoBERT scores were seen (but committed together with the results; see Limitations). Test is scored **once**, only for the final model. All models are scored with `src/evaluate.py`: macro F1 and bootstrap confidence intervals.

**Complaint types**
1. A **taxonomy of 11 complaint types** was drawn up after reading 100 negative reviews ([`docs/TAKSONOMI-KELUHAN.md`](docs/TAKSONOMI-KELUHAN.md)).
2. **Labeling.** 520 negative reviews (20 per category, from train and val) were given multi-label annotations. A second, independent labeler re-labeled 100 of them to measure consistency. Both labelers are AI; see the Limitations section.
3. **Comparing two taggers.** The labels are split per product into a build portion (364) and a test portion (156). Two taggers are compared: keyword rules and multi-label TF-IDF. The tagger is chosen by micro-F1 on the test portion.
4. **Applying the tagger.** The chosen tagger is applied to all 2,752 negative reviews. The share of each complaint type per category is computed with Wilson confidence intervals.

## Results

### 1. Sentiment from text alone

Macro F1 with 95% confidence intervals (bootstrap). Models are chosen on `val` (530 reviews). `test` (1,061 reviews) is used only **once**, for the final model.

| Model | Macro F1 val (95% CI) | Macro F1 test (95% CI) |
|---|---|---|
| Majority-class baseline | 0.342 (0.324–0.361) | – |
| TF-IDF word + Naive Bayes | 0.934 (0.913–0.953) | – |
| TF-IDF word + Logistic Regression | 0.953 (0.934–0.970) | – |
| TF-IDF character + Logistic Regression + slang normalization | 0.966 (0.951–0.981) | – |
| **IndoBERT** (`indobert-base-p1`, lr 2e-5, epoch 2) | **0.985 (0.974–0.994)** | **0.983 (0.975–0.991)** |

All configurations are in `reports/metrics.csv` and `reports/tfidf_comparison.csv`.

- **The gap is meaningful.** IndoBERT − best TF-IDF on val = +0.019, with a paired bootstrap interval of 0.006–0.034, so it does not contain 0. The selection rule was written in `docs/RENCANA.md` before the IndoBERT scores were seen, but committed together with the results (see Limitations); the outcome is in `reports/final_selection.json`.
- **Errors on val dropped from 18 to 8.** IndoBERT fixed 13 TF-IDF errors and made 3 new ones.
- **Most remaining errors are due to ambiguous labels.** 6 of the 8 IndoBERT errors are mixed 3-star reviews with inconsistent labels. Examples: "Berfungsi tapi sayangnya penyok" ("It works but unfortunately it's dented") is labeled positive, yet "Pengiriman oke, jahitannya oke, cuma pas dapet yang kancingnya rusak" ("Shipping was fine, stitching was fine, it's just that the button I got was broken") is labeled negative. Error analysis: `notebooks/02_analisis_kesalahan.ipynb`.
- **Val and test scores are almost the same** (0.985 vs 0.983), so choosing the model on val did not make the numbers too optimistic. That said, the selection slightly favors IndoBERT: its learning rate (3 values) and epoch were chosen directly on val.
- **TF-IDF is not scored on test**, because test is only for the final model.
- **Caveat:** a score this high applies to PRDECT-ID, whose sample is deliberately balanced per category (`docs/SUMBER-DATA.md`). It will not necessarily hold for Tokopedia reviews in general.

**Cost**, from `reports/model_costs.csv`:

| | TF-IDF | IndoBERT |
|---|---|---|
| Model size | 0.69 MB | 498.5 MB (about 700×) |
| Training time | 0.7 seconds on laptop CPU | 93 seconds per run on an RTX 5070 Laptop GPU (3 runs) |
| Prediction per review (laptop CPU, one at a time) | about 0.4–0.5 ms | about 34 ms (about 65–85×) |

IndoBERT is meaningfully more accurate, but far larger and slower. 34 ms per review still feels instant for a single app user. The heavier part is the model size plus PyTorch at deploy time, so the public app uses TF-IDF (see Limitations).

Implementation notes:
- IndoBERT was trained on the laptop GPU (RTX 5070; torch 2.15.0+cu132, transformers 5.24.1), not on Kaggle as originally planned. The script is the same.
- CPU latency in `reports/indobert_lr*_run.json` differs by 33–53 ms between runs because the laptop was busy. The figure in the table was re-measured three times while the laptop was idle (34.3–34.8 ms).
- The training script automatically saves val and test predictions for every run. The test predictions of the lr 3e-5 and 5e-5 runs are stored in `reports/` too, but they were not scored: in `reports/metrics.csv` only the final run has a test row.

### 2. Complaint types

**Agreement between the AI labelers.** Both labelers are AI: the second one re-labeled 100 reviews without seeing the first labeler's labels. They gave exactly the same set of complaint types on 89 of 100 reviews. Cohen's kappa per type is ≥ 0.85, except `incomplete` (0.71). `other` is too rare to measure. The remaining differences are in borderline cases, for example missing usage instructions: is it `incomplete` or `other`? This only shows that two AIs are consistent with each other, not that the labels match human judgment. Details: `reports/label_agreement.csv`.

**Tagger accuracy** on the test portion (156 reviews, 217 positive labels), measured against the AI labels:

| Tagger | Micro precision | Micro recall | Micro F1 |
|---|---|---|---|
| Keyword rules | 0.552 (0.483–0.619) | 0.516 (0.450–0.582) | 0.533 |
| **Multi-label TF-IDF** (chosen) | **0.702** (0.637–0.761) | **0.664** (0.598–0.723) | **0.682** |

- **Keywords overfit.** It scores 0.766 on the build portion, where the patterns were designed, but drops to 0.533 on test.
- **TF-IDF per complaint type:**
  - Most accurate for seller service (F1 0.81) and packaging (0.77).
  - Weakest for poor quality (0.64) and not as described (0.64).
  - Price not worth it (2 examples) and other (0 examples) are too rare in test to assess.
  - Per-type details with confidence intervals: `reports/tagger_eval.csv`.
- **The tagger tends to understate.** On the test portion, the tagger's predicted share is about **0.69–1.00 times** the label share for complaint types that are frequent enough. Conversely, "not detected" is far larger than in the labels (14.7% vs 1.3%), because reviews the tagger does not recognize are put there (`reports/tagger_prevalence.csv`). So shares from the tagger are best read as a rough lower bound. For this reason, the findings below are also checked against the shares in the 520 labels.

### 3. Findings for sellers

All shares are computed among negative reviews, with 95% Wilson confidence intervals. The category groups used:
- **Electronics:** Gaming, Camera, Electronics, Computers and Laptops, Phones and Tablets. There are 514 negative reviews, 100 of them labeled.
- **Fashion:** Women's, Men's, Kids and Baby, Muslim Fashion. There are 400 negative reviews, 80 of them labeled.

1. **Complaints are more often about the product than about service.**
   - Among the 520 labeled reviews, 79% (76–82%) mention a product problem: broken, poor quality, wrong item, not as described, or incomplete.
   - Only 35% (31–39%) mention shipping, packaging, or seller service.
   - The tagger shows the same pattern: 68% vs 34%.
   - *What this means for sellers:* checking the item before shipping (function, variant, completeness) touches more complaints than speeding up shipping.
2. **Electronics most often arrive broken or not working.**
   - Electronics 48% (44–53%), fashion 15% (12–19%).
   - In the labels: 52% vs 12%.
   - Electronics complaints are often closed with the advice "check it before shipping".
   - *What this means for electronics sellers:* test every unit before packing it, and keep proof of the test.
3. **Fashion most often has wrong item sent, poor quality, or not as described.**
   - Wrong item 25% (21–29%) vs electronics 4% (2–5%).
   - Poor quality 39% (34–44%) vs 28% (24–32%).
   - Not as described 20% (17–24%) vs 8% (6–10%).
   - The wrong items are mostly swapped colors or sizes.
   - *What this means for fashion sellers:* match color and size against the order notes before packing, confirm with the buyer if a variant is out of stock, and show an honest size chart and material photos.
4. **Service complaints usually follow a product problem.**
   - Seller service appears in 21% (20–23%) of negative reviews.
   - In the labels, 68 of 107 service complaints (64%; 54–72%) come together with a product problem. They are typically complaints, returns, or warranty claims that were ignored or made difficult.
   - *What this means for sellers:* fast responses and easy returns keep one problem item from turning into a review about the shop.
5. **Paid extra packaging is often not delivered.**
   - In the Other Products category, packaging complaints reach 26% (19–35%), the highest of all categories.
   - In its labeled sample, 8 of 20 negative reviews (22–61%) complain about bubble wrap or extra cardboard that was paid for or requested but not provided.
   - This figure comes from a small sample.
   - *What this means for sellers:* make extra-packaging orders part of the packing checklist.

The full shares per category are in `reports/complaint_shares.csv` and in the app.

## Limitations

- **Complaint labels were made by AI, not by humans.**
  - By Faiz's decision, 520 labels were made by AI (Devin) following the guide in `docs/TAKSONOMI-KELUHAN.md`. The second labeler is also an AI, which did not see the first labeler's labels.
  - High agreement does not necessarily mean the labels match human judgment, because two AIs can share the same biases.
  - So the tagger accuracy figures mean agreement with AI labels.
- **Complaint shares per category come from the tagger** (micro F1 0.68), which tends to understate.
  - The Wilson confidence intervals only cover sampling uncertainty (98–118 negative reviews per category), not tagger error.
- **The tagger was chosen using the test portion** (two candidates), so the winner's score is slightly optimistic.
- **The "rule first, scores later" order is not provable from the Git history.** The rules for choosing IndoBERT and for choosing the tagger were written before their scores were seen, but committed together with the results (`e45dec0`, `105bbda`). The Git history cannot prove that order.
- **The sample is not random.** The number of reviews per category was set by the dataset authors, so the results are not the prevalence of complaints across all of Tokopedia.
- **The app uses TF-IDF for sentiment**, not IndoBERT. The IndoBERT model is 498.5 MB, over GitHub's 100 MB per-file limit, so it cannot be part of the repo used by Streamlit Community Cloud.

## Folder structure

```
.
├── README.md / README.en.md
├── requirements.txt        for laptop and Streamlit Cloud
├── requirements-gpu.txt    extras for IndoBERT (GPU)
├── docs/
│   ├── RENCANA.md          4-week work plan + checklist
│   ├── SUMBER-DATA.md      data characteristics and limitations
│   └── TAKSONOMI-KELUHAN.md  complaint type definitions + labeling guide
├── data/
│   ├── raw/                original file (not committed, re-download with src.download)
│   ├── processed/          cleaned data (not committed)
│   ├── splits/splits.csv   train/val/test split (committed, do not regenerate)
│   └── labels/             complaint type labels (to_label.csv) and consistency check (check_labels.csv)
├── src/                    code
├── app/                    Streamlit app
├── models/                 only the small models used by the app are committed
├── notebooks/              exploration and error analysis
└── reports/                metrics, predictions, complaint shares
```

## How to run (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv     # Python 3.12; pick the same version when deploying to Streamlit Cloud
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.download      # download PRDECT-ID + check hash
python -m src.data          # data/processed/reviews.csv
python -m src.baseline      # baseline + TF-IDF -> reports/metrics.csv, models/sentiment_tfidf.joblib
python -m src.complaints    # complaint tagger + shares per category -> reports/
streamlit run app/streamlit_app.py
```

`data/splits/splits.csv` and the labels in `data/labels/` are already provided. Do not re-run `src.split`. `src.label_sample` will not overwrite existing labels.

IndoBERT needs an NVIDIA GPU and a separate environment. How to run it on Kaggle/Colab is in the docstring of `src/train_indobert.py`.

```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt -r requirements-gpu.txt
python -m src.train_indobert --lr 2e-5 --run-name indobert_lr2e5   # repeated for 3e-5 and 5e-5
```

Then, in the regular `.venv`:

```powershell
python -m src.score_predictions reports/predictions_indobert_lr2e5_val.csv --model indobert_lr2e5
python -m src.select_final      # choose the final model on val -> reports/final_selection.json
```

## Data source

Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks. *Data in Brief*, 44, 108554. https://doi.org/10.1016/j.dib.2022.108554
