"""Run once before the session: python setup_check.py

Checks your Python packages (lancedb, torch, scikit-learn), the dataset under data/
and, if the LANCEDB_* variables are set, your connection to the Enterprise cluster.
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


print("LanceDB training lab — setup check\n")


def _python():
    assert sys.version_info >= (3, 10), f"found {sys.version.split()[0]}"
    return sys.version.split()[0]


def _versions():
    import lance
    import lancedb

    return f"lancedb {lancedb.__version__}, pylance {lance.__version__}"


def _client_api():
    from lancedb.permutation import Permutation  # noqa: F401
    from lancedb.streaming import StreamingDataLoader, StreamingDataset  # noqa: F401
    return "lancedb.streaming and lancedb.permutation found"


def _ml():
    import sklearn
    import torch

    return f"torch {torch.__version__}, scikit-learn {sklearn.__version__}"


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
                           "(work/lancedb). Set the variables from the README to use your cluster.")
    db = td.connect_cluster()
    names = db.list_tables().tables
    user = os.environ.get("LAB_USER") or "(LAB_USER not set)"
    return f"{type(db).__name__}, {len(names)} tables visible, LAB_USER={user}, your table: {td.table_name()}"


step("Python >= 3.10", _python)
step("lancedb and pylance installed", _versions)
step("Training APIs (lancedb 0.42.1)", _client_api)
step("torch and scikit-learn installed", _ml)
step("SQuAD v2 dataset saved under data/", _data)
step("Connection to your Enterprise cluster", _cluster, required=False)

print("\nAll set. See you at the lab!" if ok else "\nSomething failed: check the lines above or ask the instructor.")
