# Data

This folder is where the competition CSVs live locally (`train.csv`, `test.csv`, `sample_submission.csv`). They are **not committed to this repository** — competition data is generally not redistributable, so `.gitignore` excludes `data/*.csv`.

To reproduce the notebook:

1. Download `train.csv`, `test.csv`, and `sample_submission.csv` from the GO DATA SCIENCE 5.0 competition page.
2. Place all three files directly in this `data/` folder.
3. Run [`notebooks/esg_multilabel_classification.ipynb`](../notebooks/esg_multilabel_classification.ipynb) from the `notebooks/` directory — it reads `../data/train.csv` and `../data/test.csv`.

## Schema

| Column    | Description                                                |
|-----------|--------------------------------------------------------------|
| `id`      | Unique identifier for the text sample                        |
| `text`    | The text excerpt to classify                                 |
| `E`       | Binary label — Environmental relevance (train.csv only)      |
| `S`       | Binary label — Social relevance (train.csv only)              |
| `G`       | Binary label — Governance relevance (train.csv only)          |
| `non_ESG` | Binary label — excerpt is not ESG-related (train.csv only)   |

`test.csv` contains only `id` and `text`. Labels are multi-label: `E`, `S`, and `G` can be 1 simultaneously on the same row.
