# Train a model on a LanceDB table — hands-on lab (about 60 minutes)

Build a complete training pipeline on one LanceDB table: load the data, prepare features, read a pinned version, stream it into PyTorch, checkpoint the loader, scale out to workers and ranks, and write the predictions back.

Goes with the deck **Load Data and Train Models with LanceDB Enterprise**. It runs on a laptop with no cluster (a local LanceDB folder), and the same code runs unchanged on LanceDB Enterprise.

## The concrete example: a question router

A help desk assistant receives questions and must route each one to the right knowledge base. The training data is SQuAD v2: 11,873 questions, each labelled with the Wikipedia article (one of 35) that answers it, and each with a 384-number embedding (all-MiniLM-L6-v2). You train a small network, 384 → 256 → 35, that predicts the article from the question's embedding.

```
SQuAD v2 rows ──1 LOAD──▶ training_squad ──2 PREPARE──▶ tag train-v1 ──3 READ──▶ pinned table
  (10,000 + 1,873 late)    batches + merge_insert     num_answers,              │
                           labels at ingest           is_validation             ▼
                                                                         4 STREAM: StreamingDataset
 training_squad_predictions ◀── 5 SCALE: evaluate ◀── router.pt ◀──  → StreamingDataLoader → MLP
   (one row per question)       checkpoint/resume,                    (workers, ranks, checkpoints)
                                workers, ranks
```

| Table | What it holds |
|---|---|
| `training_squad` | one row per question: `id`, `title`, `question`, `answers`, `vector`, `label` (set at ingest), `num_answers` and `is_validation` (computed with SQL); version tagged `train-v1` |
| `training_squad_labels` | the 35 labels: `label` → `title` |
| `training_squad_predictions` | written by `train.py`: `id`, `pred_label`, `pred_title`, `confidence`, `correct`, `table_version` |

On a shared cluster, set `LAB_USER` and every table name gets a `_<your-name>` suffix.

## What you'll be able to do

- Load a table in batches and upsert late or corrected rows with `merge_insert` on an indexed key, without creating duplicates on retry.
- Add feature columns with SQL (`add_columns`) and pin the training version with a tag.
- Choose a loader: in memory (scikit-learn baseline), or `StreamingDataset` for PyTorch.
- Read the loader's counters to see whether reads or your transform are the bottleneck.
- Save the loader's position with the model and resume mid-epoch.
- Run the same script with DataLoader workers and with several ranks, with `num_splits` fixed.
- Write predictions back to LanceDB and explain a mistake with a vector search.

## Before the session (10 minutes)

You need Python 3.10 to 3.13 and about 1 GB of free disk space (PyTorch is most of it).

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

`lancedb==0.42.1` comes from the LanceDB preview index: it has `lancedb.streaming` and `lancedb.permutation`. The CPU build of PyTorch is enough.

**To use your Enterprise cluster** (optional), set the details your instructor gives you:

```bash
export LANCEDB_URI="db://your-database"
export LANCEDB_API_KEY="your-api-key"
export LANCEDB_HOST_OVERRIDE="https://your-endpoint"
export LAB_USER="your-name"                  # on a shared cluster
export LANCEDB_REGION="us-east-1"            # only if the instructor gives another region
```

Without these variables, everything runs against a local folder, `work/lancedb`.

Then run the check:

```bash
python setup_check.py
```

Every line should show **OK**. A **SKIP** on the cluster line only means you are in local mode. The dataset is already in `data/` (19 MB); if it is missing, the check downloads it from Hugging Face (pinned revision).

## During the session

```bash
jupyter lab training_lab.ipynb
```

Run the cells from top to bottom. Cells marked 🧪 are short exercises with a folded solution. Every cell is safe to re-run.

| § | What you do | Deck stage | Time |
|---|---|---|---|
| 1 | load 10,000 rows in batches; upsert 1,873 late rows twice with `merge_insert` (no duplicates) · 🧪 fix one row | 1 · Load | 8 min |
| 2 | `add_columns`: `num_answers`, `is_validation`; tag `train-v1` | 2 · Prepare | 5 min |
| 3 | open the tag (a later write doesn't change it); in-memory baseline with logistic regression | 3 · Read | 6 min |
| 4 | `StreamingDataset` → PyTorch router, 5 epochs, read the counters · 🧪 clumped shuffle | 4 · Stream | 12 min |
| 5 | checkpoint after 6 batches, resume in a fresh dataset, count what's left | 5 · Scale | 6 min |
| 6 | write predictions to a table; accuracy on answerable vs unanswerable; most-confused pairs; vector search on the worst mistake · 🧪 train on every question | 5 · Scale | 10 min |
| 7 | `train.py`: a full run, crash and resume, workers, two ranks | 5 · Scale | 10 min |
| 8 | what changes on Enterprise; checklist | — | 3 min |

## `train.py` — the pipeline as a training job

```bash
python train.py --prepare                      # build the table once (load + prepare + tag)
```

```bash
python train.py --epochs 5                     # train, evaluate each epoch, write predictions
```

```bash
python train.py --epochs 5 --max-steps 40      # stop early, as if the job died...
```

```bash
python train.py --epochs 5 --resume            # ...and carry on from the checkpoint
```

```bash
python train.py --epochs 5 --num-workers 2     # DataLoader workers (forkserver)
```

```bash
python train.py --epochs 5 --ranks 2           # two ranks on this machine (CPU, gloo)
```

```bash
torchrun --nproc_per_node 2 train.py --epochs 5   # the same, started by torchrun (GPU nodes)
```

If the table doesn't exist, `train.py` builds it first. Other options: `--batch-size` (global, default 256), `--lr`, `--hidden`, `--seed`, `--num-splits` (default 8), `--all-questions` (also train on unanswerable questions), `--checkpoint-every` (default 20 steps), `--table`. See `python train.py --help`.

What it writes:

- `work/checkpoints/rank<N>.pt`: the model, the optimizer, the dataset's `state_dict()`, the epoch and step, and the table tag and version. It is written to a temp file, then renamed.
- `work/checkpoints/router.pt`: the final model, with its label list and table version.
- `<table>_predictions`: one row per validation question.
- `work/logs/rank<N>.log`: output of ranks 1 and above with `--ranks`.

Rules it follows (from the deck and the training docs):

- **Pinned data.** Every run reads tag `train-v1`. To train on new data, re-run `--prepare` or move the tag.
- **Fixed `num_splits=8`.** It must be a multiple of world size × workers; the script checks this, and that the global batch is a multiple of `num_splits`. Up to 7 surplus rows per epoch are dropped so every split has the same length.
- **No `fork`.** Workers use `forkserver`, and reopen the table with `connection_factory=reopen`, which reads credentials from the environment.
- **Checkpoints only through `StreamingDataLoader`**, which commits the loader's state only for batches the trainer has received. Resume with the same world size and `--num-splits`.

### Expected results (local, CPU, seed 42)

| Run | Result |
|---|---|
| `--prepare` | 11,873 rows; 9,498 train / 2,375 validation; 4,736 answerable train rows per epoch |
| `--epochs 5` | validation accuracy 0.807 on 1,184 answerable questions; about 8 s |
| `--max-steps 25`, then `--resume` | resumes mid-epoch 1 with 3,200 rows left |
| `--ranks 2` | same accuracy (0.808); each rank reads 2,368 rows per epoch |
| Logistic regression baseline (notebook §3) | 0.837, in under a second: it beats the 5-epoch network (0.807), a reminder to always keep a baseline |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torchrun` hangs, with warnings about `…ip6.arpa` | The machine's hostname doesn't resolve (common on Macs). Use `--ranks 2`, or start each rank yourself with `MASTER_ADDR=127.0.0.1 MASTER_PORT=29533 WORLD_SIZE=2 RANK=<n> python train.py …` |
| `--num-splits … must be a multiple of world size x workers` | For example, with 2 ranks × 4 workers, use `--num-splits 8` or 16 |
| `resume with the same world size and --num-splits` | A checkpoint belongs to one topology; start without `--resume`, or use the original settings |
| `Version train-v1 no longer exists` | The tag was removed or the table was cleaned up: run `python train.py --prepare` |
| `Expression … is not supported SQL in lance` | `add_columns` accepts arithmetic, comparisons and functions such as `array_length`, but not `CASE` in this client |
| `to_arrow()` raises on Enterprise | Read through `tbl.search().where(…).select(…).limit(n).to_arrow()`, or stream |
| A worker can't connect on Enterprise | Set the `LANCEDB_*` variables before starting Jupyter or the script: workers read them |

## Files

| File | What it is |
|---|---|
| `training_lab.ipynb` | the lab notebook |
| `train.py` | the same pipeline as a script: arguments, checkpoints, workers, ranks |
| `training_data.py` | dataset and connection helpers, shared with the other LanceDB labs |
| `setup_check.py` | the pre-session check |
| `FACILITATOR_GUIDE.md` | for the instructor: timing, talking points, reference outputs |
| `requirements.txt` | the Python packages |
| `data/squad_v2_validation.lance` | the dataset (SQuAD v2 validation split, Lance format) |

*Data: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0, via lance-format/squad-v2-lance on Hugging Face.*
