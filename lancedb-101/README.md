# LanceDB 101 — Lance format + LanceDB OSS (1-hour talk + 1-hour lab)

A hands-on introduction to **Lance**, the open columnar format for AI data, and **LanceDB OSS**, the embedded engine built on it. Everything runs on your laptop: no account and no cluster.

## What you'll be able to do

- Explain how a Lance table is stored: files, fragments, manifests and versions.
- Write, read, append, add columns, delete and time-travel with `pylance`.
- Create LanceDB tables and namespaces, and build vector, full-text and scalar indexes.
- Run vector, filtered, full-text and hybrid search, read a query plan and measure recall.

## Before the session (10 minutes, please do it ahead of time)

Requirements: Python 3.10 to 3.13 and about 1 GB of free disk space (most of it for the optional embedding model).

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
python setup_check.py
```

`setup_check.py` checks your versions, saves the dataset (about 30 MB, from Hugging Face) under `data/`, and downloads the small MiniLM embedding model. You're ready when every line shows **OK**. The embedding model is optional: without it, the lab uses a stored question vector.

## During the session

```bash
jupyter lab lancedb_101_lab.ipynb
```

Run the cells from top to bottom. Cells marked 🧪 are short exercises, and each one has a folded solution below it. The notebook writes only to `work/`, which it clears on every run, so you can start over at any time.

## Files

| File | Purpose |
|---|---|
| `lancedb_101_lab.ipynb` | The lab notebook: Part 1 covers the Lance format, Part 2 covers LanceDB |
| `lab_utils.py` | Loads the dataset and embeds questions |
| `setup_check.py` | Pre-session check and download |
| `requirements.txt` | Tested with lancedb 0.42.1 and pylance 15.0.0 |

## Dataset

SQuAD v2, validation split: 11,873 Wikipedia questions from 35 articles, each with a 384-dimension `all-MiniLM-L6-v2` embedding.
Source: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0, Lance edition [`lance-format/squad-v2-lance`](https://huggingface.co/datasets/lance-format/squad-v2-lance). Changes: 6 columns kept, a row-number `id` added, and `question_emb` renamed to `vector`.
