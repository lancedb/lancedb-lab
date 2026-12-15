"""Run once before the session: python setup_check.py

Checks your Python packages and the Functions, column-status and job client APIs, saves the dataset
under data/ (so the lab needs no download on the day), checks that the lab's Functions
import and run locally, and checks your connection to the LanceDB Enterprise cluster.
"""
import os
import sys

ok = True


def step(label, fn, required=True):
    global ok
    try:
        detail = fn()
        print(f"  OK    {label}" + (f" ({detail})" if detail else ""))
    except Exception as e:  # noqa: BLE001
        ok = ok and not required
        print(f"  {'FAIL' if required else 'SKIP'}  {label}: {type(e).__name__}: {e}")


print("LanceDB Enterprise Functions lab — setup check\n")


def _python():
    assert sys.version_info >= (3, 10), f"found {sys.version.split()[0]}"
    return sys.version.split()[0]


def _versions():
    import lance
    import lancedb

    return f"lancedb {lancedb.__version__}, pylance {lance.__version__}"


def _client_api():
    from lancedb import col, function  # noqa: F401
    from lancedb.exceptions import JobCancelledError  # noqa: F401
    from lancedb.table import Table
    from lancedb.db import DBConnection
    missing = [n for n in ("column_status", "wait_fresh", "refresh_column_async") if not hasattr(Table, n)]
    missing += [n for n in ("list_jobs", "open_job", "cancel_job") if not hasattr(DBConnection, n)]
    assert not missing, f"client too old, missing: {', '.join(missing)}"
    return "function, col, column_status, wait_fresh, list_jobs, open_job, cancel_job found"


def _function():
    from functions import question_words, slow_title, title_display

    kind = type(title_display).__name__
    out = title_display("Fresno,_California")
    assert out == "Fresno, California", f"got {out!r}"
    words = question_words("In what country is Normandy located?")
    assert words == 6, f"got {words!r}"
    assert slow_title("Black_Death") == "Black Death"
    return f"3 x {kind}: title_display, question_words, slow_title"


def _data():
    import lancedb

    import training_data as td

    if not td.LOCAL_COPY.exists():
        td.LOCAL_COPY.parent.mkdir(parents=True, exist_ok=True)
        data = td.load_squad()                       # from Hugging Face, pinned revision
        lancedb.connect(td.LOCAL_COPY.parent).create_table(td.LOCAL_COPY.stem, data, mode="overwrite")
    n = td.load_squad().num_rows
    assert n == 11873, f"expected 11,873 rows, got {n}"
    return f"{n:,} rows in data/{td.LOCAL_COPY.name}"


def _cluster():
    import training_data as td

    if not td.on_cluster():
        raise RuntimeError("LANCEDB_URI is not set to db://...: the lab will run in LOCAL mode "
                           "(Steps 3 to 9 skipped). Set the variables from the README.")
    db = td.connect_cluster()
    names = db.list_tables().tables
    user = os.environ.get("LAB_USER") or "(LAB_USER not set)"
    return f"{type(db).__name__}, {len(names)} tables visible, LAB_USER={user}, your table: {td.table_name()}"


step("Python >= 3.10", _python)
step("lancedb and pylance installed", _versions)
step("Functions, column status and job client API (lancedb 0.42.1)", _client_api)
step("The lab's Functions run locally (functions.py)", _function)
step("SQuAD v2 dataset saved under data/", _data)
step("Connection to your Enterprise cluster", _cluster, required=False)

print("\nAll set. See you at the lab!" if ok else "\nSomething failed: check the lines above or ask the instructor.")
