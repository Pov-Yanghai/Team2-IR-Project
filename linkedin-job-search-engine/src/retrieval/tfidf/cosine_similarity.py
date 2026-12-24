"""Rank documents by cosine similarity between the query and document TF-IDF vectors."""
import numpy as np

from src.retrieval import resolve_terms
from src.retrieval.tfidf.vectorizer import TfidfVectorizer


class TfidfRanker:
    def __init__(self, index):
        self.index = index
        self.vectorizer = TfidfVectorizer(index)

    def score(self, query_terms):
        """Return (document indices, cosine scores) for documents sharing >= 1 term with the query."""
        index, vec = self.index, self.vectorizer
        norms = vec.document_norms()
        scores = np.zeros(index.n_docs, dtype=np.float64)
        hit = np.zeros(index.n_docs, dtype=bool)
        q_norm_sq = 0.0
        for tid, fields, qtf in resolve_terms(index, query_terms):
            idf = vec.idf[tid]
            q_weight = (1.0 + np.log10(qtf)) * idf
            q_norm_sq += q_weight * q_weight
            docs, f = index.term_frequencies(tid, fields)
            scores[docs] += q_weight * vec.tf_weight(f) * idf
            hit[docs] = True
        matched = np.flatnonzero(hit).astype(np.int32)
        denom = norms[matched] * np.sqrt(q_norm_sq)
        cosine = np.divide(scores[matched], denom, out=np.zeros(len(matched)), where=denom > 0)
        return matched, cosine
