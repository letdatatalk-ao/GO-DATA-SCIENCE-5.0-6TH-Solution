# GODS 5.0 — GO DATA SCIENCE 5.0: ESG Text Classification

A multi-label text classification solution built for the **GO DATA SCIENCE 5.0** hackathon (Feb 14–15, 2026): predicting whether a text excerpt is **Environmental (E)**, **Social (S)**, **Governance (G)**, and/or **non-ESG** — with a text potentially belonging to several ESG pillars at once.

> **No LLM was used anywhere in this solution.** See [No-LLM Statement](#no-llm-statement) below.

## Table of contents

- [Problem](#problem)
- [No-LLM statement](#no-llm-statement)
- [Approach](#approach)
- [Results](#results)
- [Competition ranking](#competition-ranking)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Reproducing the solution](#reproducing-the-solution)
- [Data](#data)

## Problem

Each row is a short text excerpt (corporate report, sustainability disclosure, policy, or general business communication). The task is **multi-label** classification into up to four categories:

- **Environmental (E)** — climate/emissions, energy & water use, waste, pollution, biodiversity, renewables
- **Social (S)** — labor practices, health & safety, diversity & inclusion, human rights, community impact
- **Governance (G)** — board structure, ethics & anti-corruption, risk & controls, transparency, compliance
- **non-ESG** — no ESG relevance (general business/financial/legal content)

`E`, `S`, and `G` are not mutually exclusive (e.g. a passage about board oversight of emissions targets is both `E=1` and `G=1`). `non-ESG` is exclusive: it is 1 only when none of E/S/G apply.

## No-LLM statement

This solution uses **only classical, fully local, non-generative machine learning**:

- **Feature extraction:** scikit-learn `TfidfVectorizer` — word n-grams and character n-grams, i.e. sparse bag-of-n-grams statistics computed directly from the training corpus. No pretrained embeddings, no tokenizer/vocabulary from an external language model.
- **Models:** `CatBoostClassifier` (gradient-boosted decision trees), one independent binary classifier per label (E, S, G), trained from scratch on the competition's `train.csv`.
- **No** ChatGPT / Claude / Gemini / any other LLM API, **no** transformer models (BERT, RoBERTa, sentence-transformers, etc.), and **no** generative AI was used for: labeling, feature engineering, data augmentation, pseudo-labeling, prompt-based classification, or writing the modeling code itself.
- **`non-ESG`** is not predicted by a model at all — it's a deterministic rule: `non_ESG = 1` iff `E = S = G = 0`.

Everything is reproducible from the two dependencies that matter most: `scikit-learn` (TF-IDF) and `catboost` (gradient boosting).

## Approach

1. **Preprocessing** — fill missing text with empty strings; build a combined `E+S+G` string key for stratified splitting.
2. **Vectorization** (two separate TF-IDF setups, tuned per label group):
   - **S / G:** word TF-IDF, n-grams (1,2), up to 60k features, `min_df=3`, `max_df=0.95`, sublinear TF scaling.
   - **E:** word TF-IDF n-grams (1,3) up to 80k features **concatenated** with character TF-IDF (`char_wb`, n-grams 3–5, up to 50k features) — character n-grams help catch environmental terminology with heavy compounding/hyphenation (e.g. "greenhouse-gas", "eco-efficiency").
3. **Cross-validation** — 5-fold `StratifiedKFold` (seed 42) stratified on the combined E/S/G label string, so each fold preserves the label co-occurrence distribution.
4. **Modeling** — one `CatBoostClassifier` per label (E, S, G), `Logloss` objective, `F1` eval metric, early stopping on the validation fold. The E model additionally uses `class_weights` to counter its severe class imbalance.
5. **Out-of-fold (OOF) threshold tuning** — for each label, scan thresholds from 0.05 to 0.95 on the pooled OOF predictions and pick the threshold that maximizes F1, instead of assuming 0.5.
6. **Inference** — average the 5 fold models' test-set probabilities, apply the tuned per-label threshold, then derive `non_ESG` deterministically.

## Results

Out-of-fold F1 at the tuned threshold (5-fold CV, `train.csv`):

| Label | Threshold | OOF F1 |
|-------|-----------|--------|
| E     | 0.62      | 0.379  |
| S     | 0.33      | 0.893  |
| G     | 0.31      | 0.627  |
| **Macro F1** | — | **0.633** |

`S` is the easiest pillar to separate from the rest; `E` is the hardest, largely due to class imbalance and vocabulary overlap with general sustainability language.

## Competition ranking

Final standing on the **GO DATA SCIENCE 5.0** leaderboard:

| Rank | Team | Public score | Entries |
|------|------|--------------|---------|
| **6** | **Aymen Ouerghi 07** | **0.80771** | 13 |

<p align="center">
  <img src="assets/leaderboard.png" alt="GO DATA SCIENCE 5.0 leaderboard — ranked 6th with a score of 0.80771" width="820">
</p>

<p align="center"><em>Public leaderboard — finished 6th (score 0.80771), up 75 places.</em></p>

> The **0.80771** figure is the competition's public leaderboard score, computed on the hidden test set with the organizers' metric. The **0.633 Macro F1** reported in [Results](#results) is the local 5-fold cross-validation score on `train.csv` — the two are measured on different data with different splits, so they are listed separately.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── leaderboard.png         # competition leaderboard screenshot
├── data/
│   ├── README.md              # how to obtain the competition CSVs (not versioned here)
│   ├── train.csv               # (gitignored) competition training data
│   ├── test.csv                 # (gitignored) competition test data
│   └── sample_submission.csv    # (gitignored)
├── notebooks/
│   └── esg_multilabel_classification.ipynb   # full pipeline, end to end
└── submissions/
    └── submission_catboost_SG.csv            # generated by the notebook
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Reproducing the solution

1. Put `train.csv`, `test.csv`, and `sample_submission.csv` in `data/` (see [`data/README.md`](data/README.md)).
2. Launch Jupyter and run [`notebooks/esg_multilabel_classification.ipynb`](notebooks/esg_multilabel_classification.ipynb) top to bottom:

```bash
jupyter notebook notebooks/esg_multilabel_classification.ipynb
```

3. The final predictions are written to `submissions/submission_catboost_SG.csv` in the same format as `sample_submission.csv` (`id, E, S, G, non_ESG`).

## Data

The dataset is provided by the GO DATA SCIENCE 5.0 competition and is **not included** in this repository — see [`data/README.md`](data/README.md) for the schema and where to get it.
