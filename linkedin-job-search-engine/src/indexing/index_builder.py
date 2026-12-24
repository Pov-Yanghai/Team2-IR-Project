"""Build the inverted index from the processed postings."""
from array import array
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse

from src.indexing.document_stats import DocumentStats
from src.indexing.inverted_index import InvertedIndex
from src.preprocessing import FIELDS, analyze_field
from src.utils.config import Config
from src.utils.logger import get_logger

log = get_logger(__name__)

# document column that feeds each index field
SOURCE_COLUMNS = {"title": "title", "skills": "skills", "company": "company_name",
                  "location": "location", "description": "description"}


def dates_to_days(series):
    dates = pd.to_datetime(series, errors="coerce")
    days = (dates - pd.Timestamp("1970-01-01")).dt.days
    return days.fillna(0).astype("int64").to_numpy()


class IndexBuilder:
    def __init__(self, field_weights=None):
        self.field_weights = dict(field_weights or Config.FIELD_WEIGHTS)

    def build_from_dataframe(self, df, log_every=10_000):
        df = df.reset_index(drop=True)
        records = (
            {name: row[col] for name, col in SOURCE_COLUMNS.items()}
            for row in df[list(dict.fromkeys(SOURCE_COLUMNS.values()))].to_dict("records")
        )
        return self.build(records, df["job_id"].to_numpy(dtype=np.int64),
                          dates_to_days(df["listed_date"]) if "listed_date" in df else np.zeros(len(df), np.int64),
                          log_every=log_every)

    def build(self, documents, doc_ids, dates, log_every=10_000):
        """``documents`` yields one dict per posting keyed by field name."""
        vocab = {}
        rows = {f: array("i") for f in FIELDS}
        cols = {f: array("i") for f in FIELDS}
        vals = {f: array("f") for f in FIELDS}
        lengths = {f: array("i") for f in FIELDS}
        n_docs = 0
        for doc_idx, doc in enumerate(documents):
            for f in FIELDS:
                tokens = analyze_field(f, doc.get(f))
                lengths[f].append(len(tokens))
                for term, tf in Counter(tokens).items():
                    tid = vocab.setdefault(term, len(vocab))
                    rows[f].append(tid)
                    cols[f].append(doc_idx)
                    vals[f].append(tf)
            n_docs += 1
            if log_every and n_docs % log_every == 0:
                log.info("Indexed %d documents (vocabulary: %d terms)", n_docs, len(vocab))
        matrices = {}
        for f in FIELDS:
            matrices[f] = sparse.coo_matrix(
                (np.array(vals[f], dtype=np.float32),
                 (np.array(rows[f], dtype=np.int32), np.array(cols[f], dtype=np.int32))),
                shape=(len(vocab), n_docs)).tocsr()
        stats = DocumentStats(
            doc_ids=np.asarray(doc_ids, dtype=np.int64),
            field_lengths={f: np.array(lengths[f], dtype=np.int32) for f in FIELDS},
            field_weights=self.field_weights,
            dates=np.asarray(dates, dtype=np.int64),
        )
        log.info("Index built: %d documents, %d terms", n_docs, len(vocab))
        return InvertedIndex(vocab, matrices, stats)
