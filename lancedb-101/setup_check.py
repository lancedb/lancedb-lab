"""Run once before the session: python setup_check.py

Checks your environment, caches the dataset locally (so the lab needs no
network) and pre-downloads the embedding model.
"""
import sys

ok = True


def step(label, fn):
    global ok
    try:
        detail = fn()
        print(f"  OK   {label}" + (f" ({detail})" if detail else ""))
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  FAIL {label}: {e}")


print("LanceDB 101 — setup check\n")

def _python():
    assert sys.version_info >= (3, 10), f"found {sys.version.split()[0]}"
    return sys.version.split()[0]


step("Python >= 3.10", _python)


def _versions():
    import lance
    import lancedb
    import pyarrow

    return f"lancedb {lancedb.__version__}, pylance {lance.__version__}, pyarrow {pyarrow.__version__}"


step("lancedb + pylance installed", _versions)


def _data():
    import lance

    import lab_utils

    if not lab_utils.LOCAL_COPY.exists():
        lab_utils.LOCAL_COPY.parent.mkdir(parents=True, exist_ok=True)
        data = lab_utils.load_squad()  # from Hugging Face
        lance.write_dataset(data, str(lab_utils.LOCAL_COPY), mode="overwrite")
    n = lance.dataset(str(lab_utils.LOCAL_COPY)).count_rows()
    assert n == 11873, f"expected 11,873 rows, got {n}"
    return f"{n:,} rows in data/{lab_utils.LOCAL_COPY.name}"


step("SQuAD v2 dataset cached locally", _data)


def _model():
    import lab_utils

    v = lab_utils.embed("Where did the black death originate?")
    return f"{len(v)}-d vectors"


step("Embedding model (optional)", _model)

print("\nAll set — see you at the lab!" if ok else "\nSomething failed: check the lines above or ask the instructor.")
