"""BM25: sum_t IDF(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b|d|/avgdl)),
IDF(t) = ln((N - df + 0.5)/(df + 0.5) + 1). f and |d| are field-weighted."""
import numpy as np

from src.retrieval import resolve_terms
from src.utils.config import Config


class BM25Ranker:
    def __init__(self, index, k1=None, b=None):
        self.index = index
        self.k1 = Config.BM25_K1 if k1 is None else k1
        self.b = Config.BM25_B if b is None else b

    def idf(self, df):
        n = self.index.n_docs
        return np.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query_terms):
        """Return (document indices, BM25 scores) for documents matching at least one query term."""
        index = self.index
        scores = np.zeros(index.n_docs, dtype=np.float64)
        hit = np.zeros(index.n_docs, dtype=bool)
        doc_len = index.doc_lengths
        avgdl = index.avgdl or 1.0
        seen = set()
        for tid, fields, _ in resolve_terms(index, query_terms):
            if (tid, fields) in seen:
                continue
            seen.add((tid, fields))
            idf = self.idf(float(index.df[tid]))
            docs, f = index.term_frequencies(tid, fields)
            f = np.asarray(f, dtype=np.float64)
            norm = self.k1 * (1.0 - self.b + self.b * doc_len[docs] / avgdl)
            scores[docs] += idf * f * (self.k1 + 1.0) / (f + norm)
            hit[docs] = True
        matched = np.flatnonzero(hit).astype(np.int32)
        return matched, scores[matched]
