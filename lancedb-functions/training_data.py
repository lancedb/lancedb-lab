"""Shared data and connection helpers for the LanceDB Enterprise lab.

    from training_data import load_squad, connect_cluster, create_training_table, table_name

Based on the helper shared by every LanceDB Enterprise Training lab, with two additions:
- load_squad() keeps a local copy under data/ (written by setup_check.py), so the lab
  needs no Hugging Face download on the day;
- connect_cluster() falls back to a local LanceDB folder when LANCEDB_URI is not set,
  so you can dry-run the lab on a laptop. Enterprise-only steps are then skipped.

Dataset: SQuAD v2 validation split, Lance edition (Hugging Face: lance-format/squad-v2-lance).
11,873 questions about 35 Wikipedia articles, each with a 384-number question embedding
from sentence-transformers/all-MiniLM-L6-v2.
SQuAD v2 by Rajpurkar, Jia and Liang (2018), licensed CC BY-SA 4.0.
"""
import os
from pathlib import Path

import lancedb
import pyarrow as pa

HF_REPO = "lance-format/squad-v2-lance"
HF_REVISION = "5985dbde157aff136608d88debaa38f450fe43c7"   # pinned: every lab sees the same rows
TABLE_NAME = "training_squad"
DIM = 384
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HERE = Path(__file__).resolve().parent
LOCAL_COPY = HERE / "data" / "squad_v2_validation.lance"   # written by setup_check.py
LOCAL_DB = HERE / "work" / "lancedb"                       # used when LANCEDB_URI is not set
ATTRIBUTION = ("Data: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0, "
               "via lance-format/squad-v2-lance on Hugging Face.")


def load_squad(cache_dir=None, split="validation") -> pa.Table:
    """Return the canonical SQuAD v2 table (11,873 rows for the validation split).

    Uses the local copy under data/ when present; otherwise downloads the pinned
    Hugging Face revision (about 26 MB).
    """
    if split == "validation" and LOCAL_COPY.exists():
        return lancedb.connect(LOCAL_COPY.parent).open_table(LOCAL_COPY.stem).to_arrow()
    from huggingface_hub import snapshot_download

    local = snapshot_download(HF_REPO, repo_type="dataset", revision=HF_REVISION,
                              allow_patterns=[f"data/{split}.lance/*"], cache_dir=cache_dir)
    raw = lancedb.connect(Path(local) / "data").open_table(split).to_arrow()
    return pa.table({
        "id": pa.array(range(raw.num_rows), pa.int64()),   # stable row number, 0..11872
        "squad_id": raw["id"],                             # original SQuAD question id
        "title": raw["title"],                             # Wikipedia article slug, 35 values
        "question": raw["question"],
        "context": raw["context"],                         # the paragraph the question is about
        "answers": raw["answers"],                         # empty list when unanswerable
        "is_impossible": raw["is_impossible"],
        "vector": raw["question_emb"],                     # 384-d embedding of `question`
    })


def table_name(suffix: str = "") -> str:
    """training_squad, or training_squad_<LAB_USER> on a shared cluster, plus an optional suffix."""
    user = os.environ.get("LAB_USER", "").strip().lower()
    name = f"{TABLE_NAME}_{user}" if user else TABLE_NAME
    return f"{name}_{suffix}" if suffix else name


def on_cluster() -> bool:
    """True when the LANCEDB_* variables point at an Enterprise cluster."""
    return bool(os.environ.get("LANCEDB_URI", "").startswith("db://"))


def connect_cluster():
    """Connect to LanceDB Enterprise from environment variables, or to a local folder."""
    if not on_cluster():
        LOCAL_DB.mkdir(parents=True, exist_ok=True)
        return lancedb.connect(LOCAL_DB)
    kwargs = dict(
        uri=os.environ["LANCEDB_URI"],                       # db://<database>
        api_key=os.environ["LANCEDB_API_KEY"],
        host_override=os.environ["LANCEDB_HOST_OVERRIDE"],   # https://<endpoint>
        region=os.environ.get("LANCEDB_REGION", "us-east-1"),
    )
    if os.environ.get("LANCEDB_SQL_HOST_OVERRIDE"):          # only needed for SQL (lab §6)
        kwargs["sql_host_override"] = os.environ["LANCEDB_SQL_HOST_OVERRIDE"]
    return lancedb.connect(**kwargs)


def create_training_table(db, name=None, batch_rows=2000, data=None):
    """(Re)create the training table and load every row in batches of batch_rows."""
    data = data if data is not None else load_squad()
    tbl = db.create_table(name or table_name(), schema=data.schema, mode="overwrite")
    for start in range(0, data.num_rows, batch_rows):
        tbl.add(data.slice(start, batch_rows))
    return tbl


def embed_query(text):
    """Embed free text with the dataset's own model (optional: pip install sentence-transformers)."""
    from sentence_transformers import SentenceTransformer
    global _MODEL
    if "_MODEL" not in globals():
        _MODEL = SentenceTransformer(EMBED_MODEL)
    return _MODEL.encode(text, normalize_embeddings=True).tolist()
