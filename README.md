# LanceDB Labs

Hands-on labs for learning **Lance** and **LanceDB**, from the open-source format on a laptop to the features of a LanceDB Enterprise cluster. Each lab is a Jupyter notebook that comes with a pre-session check script and a README, and most go with a one-hour talk.

## The learning path

The labs build on each other. Every lab uses the same dataset, so the table you build in one is the table you use in the next.

```mermaid
flowchart LR
    A["<b>LanceDB 101</b><br/>Lance format + LanceDB OSS<br/><i>laptop only</i>"]
    B["<b>LanceDB Enterprise</b><br/>indexing jobs, caches, RTE,<br/>branches, distributed SQL"]
    C["<b>Functions</b><br/>Function columns,<br/>refresh, jobs"]
    D["<b>Training</b><br/>stream a table<br/>into PyTorch"]
    G["functions-with-gpu<br/><i>GPU worker check</i>"]
    A --> B --> C
    B --> D
    C -.-> G
```

| Lab | Folder | What you learn | Needs a cluster? | Time |
|---|---|---|---|---|
| **LanceDB 101** | [`lancedb-101/`](lancedb-101/) | How a Lance table is stored (fragments, manifests, versions); write, append, time-travel with `pylance`; vector, full-text, scalar and hybrid search with LanceDB OSS | No | 1 h talk + 1 h lab |
| **LanceDB Enterprise** | [`lancedb-enterprise/`](lancedb-enterprise/) | What Enterprise adds: background index builds, cold vs warm caches, the job framework, the Real Time Engine, tags and branches, SQL over Arrow Flight (Python, DBeaver, `lancedb` CLI) | Yes, with a local rehearsal mode | 1 h talk + 1 h lab |
| **Functions** | [`lancedb-functions/`](lancedb-functions/) | Function columns: register a Function, manual vs automatic refresh, column status, list, read and cancel jobs | Steps 3–9 only | ~50 min |
| **Functions on a GPU** | [`lancedb-functions/functions-with-gpu/`](lancedb-functions/functions-with-gpu/) | A standalone check that a Function runs on a GPU worker | Yes (runs on CPU locally) | — |
| **Training** | [`lancedb-training/`](lancedb-training/) | A full training pipeline on one table: batch load and `merge_insert`, SQL feature columns, pinned versions, `StreamingDataset` into PyTorch, checkpoint/resume, workers and ranks, predictions written back | No (same code runs on Enterprise) | ~60 min |

## How every lab works

Each lab folder is self-contained and follows the same layout and flow:

```
lancedb-<lab>/
├── README.md            ← setup, step table, checkpoints, troubleshooting
├── requirements.txt     ← pinned client (lancedb 0.42.1) and lab dependencies
├── setup_check.py       ← pre-session check: packages, dataset download, cluster connection
├── <lab>.ipynb          ← the lab itself
├── training_data.py     ← shared helpers: load the dataset, connect, create the table
├── data/                ← dataset cache, filled by setup_check.py   (git-ignored)
└── work/                ← everything the lab writes; safe to delete (git-ignored)
```

```mermaid
sequenceDiagram
    actor You
    participant Check as setup_check.py
    participant HF as Hugging Face
    participant NB as Notebook
    participant DB as LanceDB<br/>(local folder or cluster)
    You->>Check: python setup_check.py
    Check->>Check: check Python and package versions
    Check->>HF: download SQuAD v2 (Lance format, pinned revision)
    HF-->>Check: data/
    Check->>DB: try to connect (if LANCEDB_* set)
    Check-->>You: every line OK (SKIP = local mode)
    You->>NB: jupyter lab <lab>.ipynb
    NB->>DB: create training_squad, run each step
    NB-->>You: compare output with the README's checkpoints
```

1. **Before the session** (about 10 minutes): create a virtual environment, install `requirements.txt`, and run `python setup_check.py`. You are ready when every line shows **OK**.
2. **During the session**: open the notebook with `jupyter lab` and run the cells top to bottom. Cells marked 🧪 are short exercises with a folded solution. Cells are safe to re-run.
3. **Check your progress** against the *Checkpoints* table in the lab's README, and use its *Troubleshooting* table if something differs.

### Quick start

```bash
cd lancedb-101                  # or any other lab folder
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt # Functions lab: add --extra-index-url https://pypi.fury.io/lancedb/
python setup_check.py
jupyter lab
```

Requirements: Python 3.10 to 3.13, and 300 MB to 1 GB of free disk space depending on the lab (PyTorch and the optional embedding model are the large parts).

## Local mode vs cluster mode

The Enterprise, Functions and Training labs run in two modes, selected by environment variables. `training_data.py` reads them in `connect_cluster()`:

```mermaid
flowchart TD
    S{"LANCEDB_URI starts<br/>with db:// ?"}
    S -- yes --> C["<b>CLUSTER mode</b><br/>lancedb.connect(uri, api_key,<br/>host_override, region)"]
    S -- no --> L["<b>LOCAL mode</b><br/>lancedb.connect('work/lancedb')"]
    C --> E["every step runs"]
    L --> F["steps that work on LanceDB Embedded run;<br/>Enterprise-only steps print SKIPPED"]
```

Set these in the terminal that starts Jupyter; your instructor provides the values:

```bash
export LANCEDB_URI="db://your-database"
export LANCEDB_API_KEY="your-api-key"
export LANCEDB_HOST_OVERRIDE="https://your-endpoint"
export LANCEDB_SQL_HOST_OVERRIDE="..."   # Enterprise lab, SQL steps only
export LAB_USER="your-name"              # shared cluster: tables get a _your-name suffix
export LANCEDB_REGION="us-east-1"        # only if told otherwise
```

Local mode is a good way to rehearse a lab before you have cluster access. If you see `mode: LOCAL` when you expected the cluster, the variables were not set in the terminal that started Jupyter: set them and restart Jupyter.

## The shared dataset

All labs use **SQuAD v2, validation split**: 11,873 Wikipedia questions from 35 articles. Each row has a 384-dimension `all-MiniLM-L6-v2` embedding in a `vector` column.

- Source: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0, Lance edition [`lance-format/squad-v2-lance`](https://huggingface.co/datasets/lance-format/squad-v2-lance).
- `setup_check.py` downloads it once (about 20–30 MB) into the lab's `data/` folder.
- The labs create a table named `training_squad` (or `training_squad_<LAB_USER>`). The Functions lab reuses the table from the Enterprise lab, and builds it if it is missing.

## Status and testing

Every lab README ends with a *How this lab was tested* section. In short:

- **LanceDB 101** and **Training** were run end to end locally.
- **Enterprise**, **Functions** and **functions-with-gpu** were run in local mode, and their cluster-only steps were checked against the lancedb 0.42.1 client and the Enterprise docs, but **have not yet run on a live cluster**. Run each notebook once on the training cluster before a session, and update the expected outputs.

## Contributing a lab

To add a lab, follow the layout above: one folder named `lancedb-<topic>/` with a notebook, a `setup_check.py`, a pinned `requirements.txt`, and a README with *Before the session*, a step table, *Checkpoints*, *Troubleshooting*, *Files* and *How this lab was tested* sections. Write only to `work/` and cache downloads in `data/`, so both stay out of git. Then add the lab to the table at the top of this file.
