# LanceDB Enterprise — hands-on lab (1-hour talk + 1-hour lab)

Use what the **LanceDB Enterprise** platform adds on top of the open-source engine, on your own cluster: distributed indexing, the caches, the job framework, the Real Time Engine, versions and branches, and distributed SQL. Functions and computed columns have their own enablement session.

Goes with the deck **LanceDB Enterprise Deep Dive**. It follows *LanceDB 101* (Lance format and LanceDB OSS), so this lab assumes you know tables, indexes and the search builder.

## What you'll be able to do

- Say which part of the architecture runs each step: query nodes, plan executors and their caches, job workers, RTE nodes, object storage.
- Build indexes as background jobs, and read a query plan that mixes indexed and not-yet-indexed rows.
- Compare cold and warm queries.
- Find the background jobs your table produced.
- Compare a basic table with a Real Time Engine (RTE) table under the same write job.
- Tag, restore, branch and cherry-pick a table.
- Query the cluster with SQL from Python, from DBeaver through the Arrow Flight SQL JDBC driver, and from the `lancedb` CLI.

## Before the session (10 minutes, please do it ahead of time)

You need Python 3.10 to 3.13 and about 300 MB of free disk space.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Then set your connection details. The instructor gives them to you.

```bash
export LANCEDB_URI="db://your-database"
export LANCEDB_API_KEY="your-api-key"
export LANCEDB_HOST_OVERRIDE="https://your-endpoint"
export LAB_USER="your-name"                  # on a shared cluster: your tables get a _your-name suffix
export LANCEDB_REGION="us-east-1"            # only if the instructor gives another region
export LANCEDB_SQL_HOST_OVERRIDE="..."       # optional: only for the SQL steps (§6, §7 and §8)
```

**Optional, for §7 (DBeaver):** install [DBeaver Community](https://dbeaver.io) and download the Apache Arrow Flight SQL JDBC driver JAR, Maven artifact `org.apache.arrow:flight-sql-jdbc-driver` (for example 18.1.0, from Maven Central). §7 walks you through adding it to DBeaver.

**Optional, for §8 (CLI):** install the `lancedb` command-line client. On macOS: `brew install lancedb/tap/lancedb`. On Linux, download `lancedb-cli-linux-x64.tar.gz` (or `-arm64`) from your Enterprise release and check its `.sha256`. Windows: use WSL2. Check it with `lancedb --version` (0.42.0 or later).

Finally run the check:

```bash
python setup_check.py
```

It checks your packages, saves the dataset (about 26 MB, from Hugging Face) under `data/` and connects to the cluster. You're ready when every line shows **OK**. A **SKIP** on the cluster line means the variables aren't set: the lab then runs in LOCAL mode.

**No cluster yet?** Without the `LANCEDB_*` variables, everything runs against a local folder (`work/lancedb`). Every step that also works on LanceDB Embedded runs, and the Enterprise-only steps print `SKIPPED`. This is a good way to rehearse the lab.

## During the session

Start Jupyter from the terminal where you set the variables:

```bash
jupyter lab lancedb_enterprise_lab.ipynb
```

Run the cells from top to bottom. Cells marked 🧪 are short exercises, and each one has a folded solution. Every step is safe to re-run.

| § | What you do | Deck | Time |
|---|---|---|---|
| 0 | connect, load 10,000 rows; `tbl.to_arrow()` raises on Enterprise | Architecture | 5 min |
| 1 | four indexes as background builds, `wait_for_index`, `index_stats`; add 1,873 rows, read the query plan, watch them get indexed · 🧪 | Search + indexing | 11 min |
| 2 | cold vs warm timings on a fresh table, `analyze_plan` | Caching | 7 min |
| 3 | `list_jobs` | Jobs | 4 min |
| 4 | the same 19-upsert job on a basic and an RTE table | Real Time Engine | 10 min |
| 5 | tag, checkout, branch, diff, cherry-pick · 🧪 restore | Versions + branches | 9 min |
| 6 | a `GROUP BY` through Flight SQL from Python (optional) | Distributed SQL | 3 min |
| 7 | the headers a Flight SQL client sends; DBeaver with the Arrow Flight SQL JDBC driver (optional) | Distributed SQL | 6 min |
| 8 | the `lancedb` CLI: a profile from your variables, `\dt` / `\d` / `\dj`, one-shot SQL as JSON, a SQL file as CSV · 🧪, the interactive shell (optional) | Distributed SQL | 6 min |

## Checkpoints

| Step | You should see |
|---|---|
| §0 | `training_squad 10000 rows`; on the cluster, `tbl.to_arrow()` raises `NotImplementedError` |
| §1 | four indexes, each `unindexed: 0`; after the new rows, `indexed: 10000 · unindexed: 1873` and a plan with an `ANNSubIndex` branch and a `KNNVectorDistance` over `LanceScan` branch; then every index at `unindexed: 0` |
| 🧪 §1 | the scan branch is gone; ids 2403, 2482, … for the Oxygen filter |
| §2 | 10 rows and 219 rows, five timings each; `vector_idx` in the plan |
| §3 | your index builds and the reindexing from §1 in the job list |
| §4 | both tables `read back at once: 19/19`; basic 19 new versions, RTE few or none; one copy of id 10000 found by FTS |
| §5 | `rows at lab-baseline: 2000`; the branch has `has_answer`, main doesn't; restore brings back 415 Oxygen rows |
| §7 | a `jdbc:arrow-flight-sql://…` URL for your endpoint; the probe lists `database`, `lancedb-sql-protocol`, `namespace-path` and `x-api-key`; on the cluster, DBeaver returns the top 5 articles |
| §8 | `Created profile 'enterprise-lab'`; `\dt` lists your tables, `\dj` your index jobs; the same top 5 as a DataFrame; two CSV blocks from `lab_queries.sql` |

Timings, version numbers and plan text on the cluster will differ from the local run.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `mode: LOCAL` when you expected the cluster | variables not set in the terminal that started Jupyter | set them, restart Jupyter from that terminal |
| `ImportError: cannot import name 'RTEWriteSpec'` | lancedb 0.41 or older | reinstall with the `--extra-index-url` command above |
| `NotImplementedError: to_arrow() is not supported for remote tables` | table-level read on the cluster | `tbl.search().select([...]).limit(n).to_arrow()` |
| §1 stays at `unindexed: 1873` for minutes | the background index job hasn't run yet | the cell waits up to 10 minutes; check §3's job list, or move on and come back |
| search ignores an index right after `create_index` | the build is still running | `tbl.wait_for_index([...])` first |
| `TimeoutError` from `job.wait()` | the job is still running; a timeout doesn't cancel it | wait again, or `db.open_job(job_id)` later |
| `JobFailedError` | a background job failed | print `job.status()` and tell the instructor |
| a `merge_insert` is rejected | unindexed scan on the key too large, or a non-upsert form on an RTE table | index the key and wait; on RTE use `when_matched_update_all().when_not_matched_insert_all()` |
| DBeaver can't connect or authenticate | URL headers, key encoding, TLS flag or a JVM flag | see the troubleshooting table at the end of §7 in the notebook |
| `lancedb: command not found` in §8 | CLI not installed, or installed after Jupyter started | install it, then restart the kernel |
| CLI `connection failed: … /table/list` or `Unauthenticated` | REST URL wrong, or `LANCEDB_API_KEY` not set in that terminal | see the troubleshooting table at the end of §8 in the notebook |
| `count_rows()` fails on the `_rte` table | not yet available on RTE tables | count with `len(t.search().where(...).select(["id"]).limit(n).to_list())` |
| `HttpError: operation timed out` during the load | a large upload part hit the client timeout | `create_training_table(db, batch_rows=500)` |

## Files

| File | Purpose |
|---|---|
| `lancedb_enterprise_lab.ipynb` | the lab notebook, §0 to §8 |
| `training_data.py` | loads SQuAD v2, connects to the cluster (or a local folder), creates the training table |
| `setup_check.py` | pre-session check and dataset download |
| `requirements.txt` | pinned client and lab dependencies |
| `FACILITATOR_GUIDE.md` | for the instructor: agenda, slide-by-slide messages, checkpoints |

## How this lab was tested

No Enterprise cluster was available while the lab was written, so **no step has run on a live cluster yet**. The whole notebook was run in LOCAL mode on 2026-12-09 with lancedb 0.42.1, pylance 15.0.0 and Python 3.12 on macOS, twice in a row without a reset. The Enterprise-only steps (§3 jobs, §5 diff and cherry-pick, §6 SQL, the DBeaver connection in §7, and the CLI against a cluster in §8), and the background reindexing in §1, follow the LanceDB Enterprise 1.12.0 docs and the course's C.1 lab guide. The headers in §7 were captured from the lancedb client itself; the DBeaver steps follow the Apache Arrow Flight SQL JDBC driver docs and were not run against a cluster. The §8 CLI cells were run with `lancedb` 0.42.0 (Homebrew) against local stub REST and Flight SQL servers: profile creation (twice, to check it can be re-run), `\dt`, JSON and CSV output, and a two-statement `-f` file all worked. `\d` and `\dj` need a real cluster. **Run the notebook once on the training cluster before the session, and connect DBeaver and the CLI once.**

## Dataset

SQuAD v2, validation split: 11,873 Wikipedia questions from 35 articles, each with a 384-dimension `all-MiniLM-L6-v2` embedding.
Source: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0, Lance edition [`lance-format/squad-v2-lance`](https://huggingface.co/datasets/lance-format/squad-v2-lance), pinned revision. Changes: 7 columns kept, `question_emb` renamed to `vector`, and a row-number `id` added.
