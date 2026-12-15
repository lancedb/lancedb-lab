# LanceDB Enterprise · Functions lab

Four exercises on Function columns, on your own LanceDB Enterprise cluster, about 50 minutes:

1. **Manual refresh:** add a `title_display` column with automatic refresh **off**, check that nothing fills it, then run the refresh yourself.
2. **Automatic refresh:** add a `question_words` column with automatic refresh **on** and watch the server fill it; then add rows and see that only this column catches up on its own.
3. **Job status:** list the table's jobs and read one job's status, progress and result.
4. **Cancel a job:** start a refresh that would take hours, watch its progress, and cancel it.

It runs on the SQuAD v2 training table from Lab B (`training_squad`); if the table doesn't exist, Step 1 builds it.

## What you'll be able to do

- Say what registering a Function does (an image build and an immutable version) and what refreshing a column does (a backfill job that fills only the rows without a current value).
- Choose between automatic and manual refresh with `auto_refresh_enabled` (on by default), and read a column's state with `column_status`.
- Find a job by table or by id, read its status, progress and result, and cancel it.

## Before the session (10 minutes, please do it ahead of time)

You need Python 3.10 to 3.13 and about 300 MB of free disk space.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install --extra-index-url https://pypi.fury.io/lancedb/ -r requirements.txt
```

The lab needs `lancedb==0.42.1`, the client the notebook was checked against: the exercises use its `lancedb.function` API, automatic-refresh options on `add_columns`, column status (`column_status`, `wait_fresh`) and job handles (`list_jobs`, `open_job`, `cancel`). The 0.41.0 client from Labs A and B exports the earlier `udf` API instead, so the lab does not run on it. If your cluster runs another release, your instructor will tell you which client to install.

Then set your connection details. The instructor gives them to you.

```bash
export LANCEDB_URI="db://your-database"
export LANCEDB_API_KEY="your-api-key"
export LANCEDB_HOST_OVERRIDE="https://your-endpoint"
export LAB_USER="your-name"                  # on a shared cluster: your tables get a _your-name suffix
export LANCEDB_REGION="us-east-1"            # only if the instructor gives another region
```

Finally run the check:

```bash
python setup_check.py
```

It checks your packages and the Functions, column-status and job client APIs, runs the lab's Functions locally, saves the dataset (about 26 MB, from Hugging Face) under `data/` and connects to the cluster. You're ready when every line shows **OK**. A **SKIP** on the cluster line means the variables aren't set: the lab then runs in LOCAL mode.

**No cluster yet?** Without the `LANCEDB_*` variables, everything runs against a local folder (`work/lancedb`). Steps 1 and 2 run on LanceDB Embedded; Steps 3 to 9 and the clean-up print `SKIPPED`. This is a good way to rehearse the setup.

## During the session

Start Jupyter from the terminal where you set the variables:

```bash
jupyter lab functions_lab.ipynb
```

Run the cells from top to bottom, in one kernel: each step uses names from earlier steps.

| Step | What you do | Time |
|---|---|---|
| 1 | connect, open or build `training_squad` | 5 min |
| 2 | import `title_display`, `question_words` and `slow_title` from `functions.py` and call them locally | 5 min |
| 3 | **Exercise 1:** register `title_display`, `add_columns(..., auto_refresh_enabled=False)`, check after a minute that nothing filled it | 5 min |
| 4 | **Exercise 1:** `refresh_column_async("title_display")` fills all 11,873 rows | 5 min |
| 5 | **Exercise 2:** register `question_words`, `add_columns(..., auto_refresh_enabled=True, auto_refresh_interval_seconds=60)`, `wait_fresh` until the server's own job fills it | 7 min |
| 6 | **Exercise 2:** add three rows: `question_words` refreshes on its own, `title_display` waits for a manual refresh | 5 min |
| 7 | **Exercise 3:** `db.list_jobs(table=...)`, then `db.open_job(id)` with `status()`, `progress()` and `result()` | 5 min |
| 8 | **Exercise 4:** register `slow_title` (one second per row), start its refresh and watch it for a minute | 5 min |
| 9 | **Exercise 4:** `cancel()` the job; `wait()` raises `JobCancelledError` | 5 min |

Steps 3 to 9 run on the cluster only. Each registration builds an image, so Steps 3, 5 and 8 take a few minutes.

## Checkpoints

| Step | You should see |
|---|---|
| 1 | `training_squad 11873` and `vector_idx` in the index list |
| 2 | `FunctionDefinition`, `Fresno, California`, `6`, `Black Death (1.0 s)` |
| 3 | `title_display: ... never computed 11873 ... auto refresh OFF` |
| 4 | `finished | rows assigned: 11873 | rows failed: 0`, then `fresh 11873` and a `manual` last refresh job |
| 5 | `question_words: ... fresh 11873 ... auto refresh ON`, last refresh job `automatic` |
| 6 | after the automatic refresh, `question_words` has `never computed 0` and `title_display` `never computed 3`; the manual refresh then fills 3 rows |
| 7 | the table's jobs, and the Step 4 job's `result()` with 11873 rows assigned |
| 8 | `running`, with thousands of rows remaining |
| 9 | `JobCancelledError`, `status: cancelled`, `title_slow` mostly `never computed` |

Job ids, version numbers, timings and the state names in brackets will differ on your cluster.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `mode: LOCAL` when you expected the cluster | variables not set in the terminal that started Jupyter | set them, restart Jupyter from that terminal |
| `ImportError: cannot import name 'function' from 'lancedb'`, or no `column_status` | the lancedb client is too old | reinstall with the `--extra-index-url` command above, restart the kernel |
| `ValueError: @function requires inspectable Python source` | the Function was defined in a notebook cell | keep it in `functions.py` and import it |
| binding error at `add_columns` about a nullable column | a Function parameter is `str`, the column is nullable | annotate it `Optional[str]`, as in `functions.py` |
| `NotImplementedError: ... Function catalog operations are not supported by this database` | connected to a local database | Steps 3 to 9 need the cluster: check the variables |
| `add_columns` fails on a re-run | the column already exists | the notebook's `add_function_column` skips existing columns; go on to the next step |
| Step 5 or 6 waits until the timeout | the automatic refresh hasn't been scheduled yet, or this deployment doesn't run it | `show_status("question_words")`: check `auto refresh ON`, its state and the last refresh job; ask the instructor |
| `waiting_for_capacity` for a long time | no Function worker is free yet | wait; on a shared cluster other attendees' jobs may be running |
| `TimeoutError` from `job.wait()` | the job is still running; a timeout doesn't cancel it | wait again, or `db.open_job(job_id)` later |
| `JobFailedError` from `job.wait()` | the Function or the refresh failed | print `job.status()` and `job.failure()`, fix the cause, refresh again; finished batches are kept |
| `NotImplementedError: to_arrow() is not supported for remote tables` | table-level read on the cluster | `tbl.search().select([...]).limit(n).to_arrow()` |
| search ignores an index right after `create_index` | the build is still running | `tbl.wait_for_index([...])` first |
| `HttpError: operation timed out` during the load | a large upload part hit the client timeout | `create_training_table(db, batch_rows=500)` |

## Clean up

The last cell of the notebook deletes the three rows Step 6 added and drops the lab-only columns `question_words` and `title_slow`. Keep `training_squad` with its `title_display` column: Section C.2 · Running Workflows uses it.

## Files

| File | Purpose |
|---|---|
| `functions_lab.ipynb` | the lab notebook: Steps 1 to 9 and clean-up |
| `functions.py` | the three Functions: `title_display`, `question_words` and `slow_title` (a Function must live in a .py file) |
| `training_data.py` | loads SQuAD v2, connects to the cluster (or a local folder), creates the training table; same helper as the Enterprise lab |
| `setup_check.py` | pre-session check and dataset download |
| `requirements.txt` | pinned client (lancedb 0.42.1) and lab dependencies |
| `functions-with-gpu/` | a separate check that runs a Function on a GPU worker (see its README) |

## How this lab was tested

**Steps 3 to 9 have not run on a live cluster yet.** Every client call they make (`add_columns` with `auto_refresh_enabled` and `auto_refresh_interval_seconds`, `column_status`, `wait_fresh`, `refresh_column_async`, `list_jobs`, `open_job`, `cancel`, `JobCancelledError`) was checked against the lancedb 0.42.1 client source, and the three Functions build and produce registration payloads with nullable inputs; their expected output is the shape that client and the docs describe. On 2026-12-14 the notebook ran in LOCAL mode (lancedb 0.42.1, Python 3.13, macOS) on a small synthetic table: Steps 1 and 2 matched their checkpoints, Steps 3 to 9 and the clean-up printed `SKIPPED`, and Step 6's row copy and the clean-up's delete worked on the local table. **Run it once on the training cluster before the session**, and update the expected outputs with what you see (state names in brackets, job types, timings).

## Dataset

SQuAD v2, validation split: 11,873 Wikipedia questions from 35 articles, each with a 384-dimension `all-MiniLM-L6-v2` embedding.
Source: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0, Lance edition [`lance-format/squad-v2-lance`](https://huggingface.co/datasets/lance-format/squad-v2-lance), pinned revision. Changes: 7 columns kept, `question_emb` renamed to `vector`, and a row-number `id` added.
