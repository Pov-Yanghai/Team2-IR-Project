"""TF-IDF weights: w(t,d) = (1 + log10 f(t,d)) * log10(N / df(t)), f = field-weighted tf."""
import numpy as np


class TfidfVectorizer:
    def __init__(self, index):
        self.index = index
        self._idf = None

    @property
    def idf(self):
        if self._idf is None:
            df = np.maximum(self.index.df, 1).astype(np.float64)
            self._idf = np.log10(self.index.n_docs / df)
        return self._idf

    @staticmethod
    def tf_weight(f):
        return 1.0 + np.log10(np.asarray(f, dtype=np.float64))

    def compute_document_norms(self):
        """Euclidean norm of every document vector (pre-computed once at indexing time)."""
        w = self.index.weighted_matrix()
        rows = np.repeat(np.arange(w.shape[0]), np.diff(w.indptr))
        weights = self.tf_weight(w.data) * self.idf[rows]
        return np.sqrt(np.bincount(w.indices, weights=weights * weights, minlength=w.shape[1]))

    def fit(self):
        self.index.tfidf_norms = self.compute_document_norms()
        return self

    def document_norms(self):
        if self.index.tfidf_norms is None:
            self.fit()
        return self.index.tfidf_norms
