"""Helpers for the LanceDB 101 lab: load SQuAD v2 and embed questions.

Data: SQuAD v2 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0,
Lance edition lance-format/squad-v2-lance on Hugging Face (validation split).
"""
from pathlib import Path

import pyarrow as pa

HF_URI = "hf://datasets/lance-format/squad-v2-lance/data"
LOCAL_COPY = Path(__file__).resolve().parent / "data" / "squad_v2_validation.lance"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _prepare(src: pa.Table) -> pa.Table:
    """Keep the lab's 6 columns, add a row-number id and rename question_emb -> vector."""
    return pa.table(
        {
            "id": pa.array(range(src.num_rows), pa.int64()),
            "title": src["title"],
            "question": src["question"],
            "answers": src["answers"],
            "is_impossible": src["is_impossible"],
            "vector": src["question_emb"],
        }
    )


def load_squad() -> pa.Table:
    """Return the 11,873-row SQuAD v2 validation split as an Arrow table.

    Uses the local copy written by setup_check.py when present (no network),
    otherwise reads it from Hugging Face (~30 MB).
    """
    import lance

    if LOCAL_COPY.exists():
        return lance.dataset(str(LOCAL_COPY)).to_table()
    import lancedb

    src = lancedb.connect(HF_URI).open_table("validation").to_arrow()
    return _prepare(src)


_model = None


def embed(text: str) -> list[float]:
    """Embed a question with the same MiniLM model used to build the dataset."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # optional dependency
            raise RuntimeError(
                "sentence-transformers is not installed: use a row's vector instead, "
                "or run `pip install sentence-transformers`."
            ) from e
        _model = SentenceTransformer(MODEL_NAME)
    return _model.encode(text, normalize_embeddings=True).tolist()
