"""Field-aware inverted index stored as sparse term x document matrices (one per field).

Row ``t`` of a matrix is the postings list of term ``t`` (document indices sorted ascending)
and its data are the term frequencies in that field. All retrieval models share this structure.
"""
import numpy as np

from src.indexing.document_stats import DocumentStats

_EMPTY = np.empty(0, dtype=np.int32)


class InvertedIndex:
    def __init__(self, vocab, field_matrices, stats: DocumentStats, tfidf_norms=None):
        self.vocab = vocab
        self.field_matrices = {}
        for name, matrix in field_matrices.items():
            matrix = matrix.tocsr()
            matrix.sort_indicess()
            self.field_matrices[name] = matrix
        self.stats = stats
        self.tfidf_norms = tfidf_norms
        self._weighted = None
        self._df = None

    # ---- collection statistics -------------------------------------------------------------
    @property
    def n_docs(self):
        return self.stats.n_docs

    @property
    def n_terms(self):
        return len(self.vocab)

    @property
    def doc_ids(self):
        return self.stats.doc_ids

    @property
    def doc_lengths(self):
        return self.stats.doc_lengths

    @property
    def avgdl(self):
        return self.stats.avgdl

    def weighted_matrix(self):
        """Sum over fields of weight * tf  (the weighted term frequency f(t, d))."""
        if self._weighted is None:
            total = None
            for name, matrix in self.field_matrices.items():
                part = matrix * float(self.stats.field_weights[name])
                total = part if total is None else total + part
            total = total.tocsr()
            total.eliminate_zeros()
            total.sort_indices()
            self._weighted = total
        return self._weighted

    @property
    def df(self):
        """Document frequency of every term (over all fields)."""
        if self._df is None:
            self._df = np.diff(self.weighted_matrix().indptr).astype(np.int64)
        return self._df

    # ---- postings access -------------------------------------------------------------------
    def term_id(self, term):
        return self.vocab.get(term)

    def all_doc_indices(self):
        return np.arange(self.n_docs, dtype=np.int32)

    def _uses_all_fields(self, fields):
        return fields is None or set(fields) >= set(self.field_matrices)

    @staticmethod
    def _row(matrix, term_id):
        start, end = matrix.indptr[term_id], matrix.indptr[term_id + 1]
        return matrix.indices[start:end], matrix.data[start:end]

    def doc_indices(self, term_id, fields=None):
        """Sorted unique document indices containing the term in ``fields`` (None = any field)."""
        if self._uses_all_fields(fields):
            return self._row(self.weighted_matrix(), term_id)[0]
        parts = [self._row(self.field_matrices[f], term_id)[0] for f in fields if f in self.field_matrices]
        if not parts:
            return _EMPTY
        return parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))

    def term_frequencies(self, term_id, fields=None):
        """(document indices, weighted term frequency f(t, d)) restricted to ``fields``."""
        if self._uses_all_fields(fields):
            return self._row(self.weighted_matrix(), term_id)
        idx_parts, data_parts = [], []
        for f in fields:
            if f not in self.field_matrices:
                continue
            idx, data = self._row(self.field_matrices[f], term_id)
            idx_parts.append(idx)
            data_parts.append(data.astype(np.float64) * self.stats.field_weights[f])
        if not idx_parts:
            return _EMPTY, np.empty(0)
        if len(idx_parts) == 1:
            return idx_parts[0], data_parts[0]
        idx = np.concatenate(idx_parts)
        data = np.concatenate(data_parts)
        unique, inverse = np.unique(idx, return_inverse=True)
        return unique, np.bincount(inverse, weights=data, minlength=len(unique))
