"""Register the GPU Function, backfill a column with it, and check that the work ran on a GPU.

    python run_gpu_check.py                  # on the cluster (LANCEDB_* variables set)
    python run_gpu_check.py --rows 20000     # add 20,000 rows this run instead of 5,000
    python run_gpu_check.py --append-only    # only add rows to the existing table, refresh, check

Without LANCEDB_URI set, it runs the Function locally on CPU (require_gpu=False), so you can
check the code before touching the cluster.

The check passes when every row has a value, every `device` is a CUDA device (not "cpu"),
every `l2_norm` matches NumPy, and `nearest_code` matches NumPy on a sample of rows. It also
prints how long the GPU worked per batch and the TFLOPS it reached.

Each run appends --rows new rows (5,000 by default) to the table, so the refresh always has
work to do: the run passes only if the backfill fills exactly those new rows, plus any left
empty by an earlier run.

--append-only skips the Function and table set-up: it needs the table and its gpu_check
column to exist already (from a normal run), adds the new rows, runs the refresh, waits for
it, and checks only the rows it added (plus that no row in the table is left empty). It
never registers a Function or rebinds the column, whatever changed in gpu_functions.py.

Safe to rerun: it cancels jobs left on the table by an interrupted run, reuses the
registered Function when its source and runtime are unchanged, and never overwrites the
table: when the Function was re-registered, it binds the column to the new version, so all
rows are refreshed. Ctrl-C or a timeout cancels the job it was waiting on.
"""
import argparse
import os
import sys
import time
from collections import Counter
from datetime import timedelta

import numpy as np
import pyarrow as pa

import lancedb
from lancedb import col

from gpu_functions import CODEBOOK_SEED, CODEBOOK_SIZE, DIM, gpu_check

COLUMN = "gpu_check"
CODE_SAMPLE = 500           # rows whose nearest_code is recomputed with NumPy

# The refresh supervisor and planning pods default to 4 CPU / 8 GiB / 20 GiB. On nodes with
# 4 vCPUs (Azure Standard_NC4as_T4_v3 allocates 3860m) they never schedule, so ask for less.
SMALL_POD = {
    "cpu_millis": 1000,
    "memory_bytes": 4 << 30,
    "ephemeral_storage_bytes": 10 << 30,
}
# Every key is required; rows_per_worker and fragments_per_worker are the server defaults.
PLANNING = {
    "resources": SMALL_POD,
    "max_workers": 1,
    "rows_per_worker": 10_000,
    "fragments_per_worker": 100,
}


def make_data(start: int, rows: int) -> pa.Table:
    """Rows with ids start .. start+rows-1 and random 384-dim vectors."""
    rng = np.random.default_rng(start)
    vectors = rng.standard_normal((rows, DIM), dtype=np.float32)
    return pa.table({
        "id": pa.array(np.arange(start, start + rows), type=pa.int64()),
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), DIM),
    })


def wrong_codes(rows: list[dict]) -> list[int]:
    """Recompute nearest_code with NumPy for a sample of rows; return the ids that differ.

    A row counts as right when the code the GPU picked is as similar (within 1e-4) as the
    best code NumPy finds, so a near-tie broken differently is not an error.
    """
    codes = np.random.default_rng(CODEBOOK_SEED).standard_normal(
        (CODEBOOK_SIZE, DIM), dtype=np.float32)
    codes /= np.linalg.norm(codes, axis=1, keepdims=True)
    sample = rows[:: max(1, len(rows) // CODE_SAMPLE)]
    vecs = np.asarray([r["vector"] for r in sample], dtype=np.float32)
    sims = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)) @ codes.T
    got = np.asarray([r[COLUMN]["nearest_code"] for r in sample])
    picked = sims[np.arange(len(sample)), got]
    return [r["id"] for r, p, best in zip(sample, picked, sims.max(axis=1)) if p < best - 1e-4]


def verify(rows: list[dict], expected_rows: int, *, expect_gpu: bool) -> bool:
    """Every row has a value, its norm and nearest code match NumPy, and it ran on a GPU."""
    missing = [r["id"] for r in rows if r[COLUMN] is None]
    done = [r for r in rows if r[COLUMN] is not None]
    devices = Counter(r[COLUMN]["device"] for r in done)
    wrong = [r["id"] for r in done if not np.isclose(
        r[COLUMN]["l2_norm"], np.linalg.norm(np.asarray(r["vector"], dtype=np.float32)), rtol=1e-4)]
    bad_codes = wrong_codes(done) if done else []

    print(f"rows read back: {len(rows)} of {expected_rows} | without a value: {len(missing)}"
          f" | wrong norm: {len(wrong)} | wrong nearest_code: {len(bad_codes)}"
          f" (of {min(len(done), CODE_SAMPLE)} checked)")
    print("devices:", dict(devices))
    if done:
        # One (gpu_ms, tflops) pair per batch: every row of a batch carries the same values.
        batches = {(r[COLUMN]["gpu_ms"], r[COLUMN]["tflops"]) for r in done}
        ms = np.array([b[0] for b in batches])
        tf = np.array([b[1] for b in batches])
        print(f"GPU work: {len(batches)} batches | {ms.sum() / 1000:.1f}s in total"
              f" | per batch median {np.median(ms):.0f} ms, max {ms.max():.0f} ms"
              f" | median {np.median(tf):.1f} TFLOPS")
    on_gpu = bool(devices) and "cpu" not in devices
    if expect_gpu and not on_gpu:
        print("FAIL: some rows were not computed on a GPU")
    ok = (len(rows) == expected_rows and not missing and not wrong and not bad_codes
          and (on_gpu or not expect_gpu))
    print("PASS" if ok else "FAIL")
    return ok


def run_local(data: pa.Table) -> bool:
    print("LOCAL mode: LANCEDB_URI is not set, running the Function here on CPU")
    instance = gpu_check(require_gpu=False, layers=2)     # a shallow network: CPUs are slow
    out = instance(data["vector"].combine_chunks())
    rows = [{"id": i, "vector": v, COLUMN: o} for i, v, o in zip(
        data["id"].to_pylist(), data["vector"].to_pylist(), out.to_pylist())]
    return verify(rows, data.num_rows, expect_gpu=False)


def wait_or_cancel(job, timeout: timedelta):
    """Wait for a server-side job; cancel it on Ctrl-C or timeout so no job is left behind."""
    try:
        return job.wait(timeout=timeout)
    except (KeyboardInterrupt, TimeoutError):
        print(f"\ncancelling job {job.id}")
        job.cancel()
        raise


def cancel_leftover_jobs(db, table: str) -> None:
    """Cancel jobs still running on the table from an earlier, interrupted run."""
    try:
        leftovers = list(db.list_jobs(table=table, state="in_progress"))
    except Exception as e:                      # the table doesn't exist yet
        print(f"no jobs to check on {table} ({type(e).__name__})")
        return
    for j in leftovers:
        print(f"cancelling leftover {j.job_type} job {j.job_id} on {table}")
        db.cancel_job(j.job_id)


def matching_version(db):
    """The latest registered gpu_check, if it has the same source, runtime and controls."""
    try:
        latest = db.get_function(gpu_check.registration_request.name)
    except Exception:                           # never registered
        return None
    local = gpu_check.registration_request
    checks = {
        "source_digest": (latest.source_digest, local.artifact.digest),
        "runtime_digest": (latest.runtime_digest, local.runtime.digest),
        "batch_size": (latest.batch_size, local.batch_size),
        "row_timeout_seconds": (latest.row_timeout_seconds, local.row_timeout_seconds),
    }
    differ = {k: v for k, v in checks.items() if v[0] != v[1]}
    for k, (server, here) in differ.items():
        print(f"{latest.name} v{latest.version}: {k} differs (server {server!r}, local {here!r})")
    return None if differ else latest


def ensure_function(db):
    """Reuse the registered version when nothing changed; otherwise register a new one."""
    version = matching_version(db)
    if version is not None:
        print(f"reusing {version.name} v{version.version} (source and runtime unchanged)")
        return version, False
    t0 = time.time()
    version = wait_or_cancel(db.create_function_async(gpu_check), timedelta(minutes=30))
    print(f"registered {version.name} v{version.version} in {time.time() - t0:.0f}s")
    return version, True


def ensure_table(db, name: str, rows: int, version, new_version: bool):
    """Append `rows` new rows to the table, creating it on the first run.

    The table is never overwritten (the server refuses to drop Function columns that
    way). When the Function was just re-registered, or the column is missing, the column
    is dropped and bound again to the current version, so every row is refreshed with it.
    """
    try:
        tbl = db.open_table(name)
    except Exception:                           # doesn't exist yet
        tbl = None

    if tbl is None:
        tbl = db.create_table(name, make_data(0, rows))
        tbl.add_columns({COLUMN: version(vector=col("vector"))})
        print(f"created table {name}: {rows} rows, columns {tbl.schema.names}")
        return tbl

    if new_version or COLUMN not in tbl.schema.names:
        if COLUMN in tbl.schema.names:
            tbl.drop_columns([COLUMN])
        tbl.add_columns({COLUMN: version(vector=col("vector"))})
        print(f"bound {COLUMN} to {version.name} v{version.version}: every row will be refreshed")

    start = tbl.count_rows()                    # ids are 0..n-1: rows are only ever appended
    tbl.add(make_data(start, rows))             # the new rows have no gpu_check value yet
    print(f"appended {rows} rows to {name} (ids {start}..{start + rows - 1}),"
          f" {tbl.count_rows()} rows in total")
    return tbl


def append_rows(db, name: str, rows: int):
    """--append-only: add `rows` rows to the existing table; return it and the first new id."""
    try:
        tbl = db.open_table(name)
    except Exception as e:
        raise SystemExit(f"--append-only needs table {name}: run without it first ({e})")
    if COLUMN not in tbl.schema.names:
        raise SystemExit(f"--append-only needs column {COLUMN} on {name}: run without it first")
    start = tbl.count_rows()                    # ids are 0..n-1: rows are only ever appended
    tbl.add(make_data(start, rows))
    print(f"appended {rows} rows to {name} (ids {start}..{start + rows - 1}),"
          f" {tbl.count_rows()} rows in total")
    return tbl, start


def run_cluster(rows: int, append_only: bool = False) -> bool:
    db = lancedb.connect(
        uri=os.environ["LANCEDB_URI"],
        api_key=os.environ["LANCEDB_API_KEY"],
        host_override=os.environ["LANCEDB_HOST_OVERRIDE"],
        sql_host_override=os.environ.get("LANCEDB_SQL_HOST_OVERRIDE", "http://localhost:10025"),
        region=os.environ.get("LANCEDB_REGION", "us-east-1"),
    )
    user = os.environ.get("LAB_USER", "").strip().lower()
    name = f"gpu_check_{user}" if user else "gpu_check"

    # 0. Clean up after an interrupted run, so its job can't race this one.
    cancel_leftover_jobs(db, name)

    if append_only:
        # 1-2. Only add rows: the table and its Function column are used as they are.
        tbl, first_new = append_rows(db, name, rows)
    else:
        # 1. Register (builds the torch + CUDA image) only if the Function changed.
        version, new_version = ensure_function(db)

        # 2. The table, with the Function bound as a column, and `rows` new rows without a value.
        tbl = ensure_table(db, name, rows, version, new_version)
        first_new = 0                           # check every row
    empty = tbl.count_rows(f"{COLUMN} IS NULL")
    print(f"rows without a value before the refresh: {empty}")

    # 3. Backfill: fills only rows without a value, i.e. this run's new rows.
    t0 = time.time()
    job = tbl.refresh_column_async(
        COLUMN, supervisor_resources=SMALL_POD, planning_workers=PLANNING
    )
    print("refresh job", job.id)
    result = wait_or_cancel(job, timedelta(minutes=30))
    print(f"{job.status()} in {time.time() - t0:.0f}s | rows assigned: {result.rows_assigned}"
          f" | rows failed: {result.rows_failed}")

    backfilled = result.rows_assigned == empty and result.rows_failed == 0
    if not backfilled:
        print(f"FAIL: the refresh assigned {result.rows_assigned} rows, expected {empty}")

    # 4. Read back and verify (to_arrow() is not available on remote tables): every row, or
    #    with --append-only the rows this run added, plus no empty row left in the table.
    total = tbl.count_rows()
    if first_new:
        left_empty = tbl.count_rows(f"{COLUMN} IS NULL")
        print(f"rows without a value in the whole table after the refresh: {left_empty}")
        backfilled = backfilled and left_empty == 0
    expected = total - first_new
    read = (tbl.search().where(f"id >= {first_new}")
            .select(["id", "vector", COLUMN]).limit(expected).to_list())
    return verify(read, expected, expect_gpu=True) and backfilled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=5000, help="rows to add this run")
    parser.add_argument("--append-only", action="store_true",
                        help="only add rows to the existing table, refresh it and check them")
    args = parser.parse_args()
    print("lancedb", lancedb.__version__)
    on_cluster = os.environ.get("LANCEDB_URI", "").startswith("db://")
    if args.append_only and not on_cluster:
        raise SystemExit("--append-only needs the cluster: set the LANCEDB_* variables")
    ok = (run_cluster(args.rows, append_only=args.append_only) if on_cluster
          else run_local(make_data(0, args.rows)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
