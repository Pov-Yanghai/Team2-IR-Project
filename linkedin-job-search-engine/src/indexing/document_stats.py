"""Collection statistics: document ids, per-field lengths, weighted lengths, dates."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DocumentStats:
    doc_ids: np.ndarray                      # original job_id per document index
    field_lengths: dict                      # field -> int array of token counts
    field_weights: dict                      # field -> weight
    dates: np.ndarray                        # listing date as days since epoch (0 = unknown)
    _doc_lengths: np.ndarray = field(default=None, repr=False)

    @property
    def n_docs(self):
        return len(self.doc_ids)

    @property
    def doc_lengths(self):
        """Weighted document length: sum over fields of weight * field length."""
        if self._doc_lengths is None:
            total = np.zeros(self.n_docs, dtype=np.float64)
            for name, lengths in self.field_lengths.items():
                total += self.field_weights[name] * np.asarray(lengths, dtype=np.float64)
            self._doc_lengths = total
        return self._doc_lengths

    @property
    def avgdl(self):
        return float(self.doc_lengths.mean()) if self.n_docs else 0.0
