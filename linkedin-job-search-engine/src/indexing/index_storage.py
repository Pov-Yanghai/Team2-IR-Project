"""Serialise / load the index so it is built once and loaded at application start."""
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import sparse

from src.indexing.document_stats import DocumentStats
from src.indexing.inverted_index import InvertedIndex
from src.preprocessing import FIELDS

VERSION = 1


def index_exists(directory):
    return (Path(directory) / "meta.json").is_file()


def save_index(index, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, matrix in index.field_matrices.items():
        sparse.save_npz(directory / f"field_{name}.npz", matrix, compressed=False)
    with open(directory / "vocab.pkl", "wb") as fh:
        pickle.dump(index.vocab, fh, protocol=pickle.HIGHEST_PROTOCOL)
    arrays = {"doc_ids": index.stats.doc_ids, "dates": index.stats.dates}
    for name, lengths in index.stats.field_lengths.items():
        arrays[f"len_{name}"] = lengths
    np.savez(directory / "stats.npz", **arrays)
    if index.tfidf_norms is not None:
        np.save(directory / "tfidf_norms.npy", index.tfidf_norms)
    meta = {"version": VERSION, "n_docs": index.n_docs, "n_terms": index.n_terms,
            "fields": list(index.field_matrices), "field_weights": index.stats.field_weights,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_index(directory):
    directory = Path(directory)
    if not index_exists(directory):
        raise FileNotFoundError(f"No index found in {directory}. Run: python scripts/build_index.py")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    matrices = {f: sparse.load_npz(directory / f"field_{f}.npz") for f in meta.get("fields", FIELDS)}
    with open(directory / "vocab.pkl", "rb") as fh:
        vocab = pickle.load(fh)
    with np.load(directory / "stats.npz") as data:
        stats = DocumentStats(
            doc_ids=data["doc_ids"], dates=data["dates"],
            field_lengths={f: data[f"len_{f}"] for f in matrices},
            field_weights=meta["field_weights"])
    norms_path = directory / "tfidf_norms.npy"
    norms = np.load(norms_path) if norms_path.is_file() else None
    return InvertedIndex(vocab, matrices, stats, tfidf_norms=norms)
