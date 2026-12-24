"""Retrieval models (Boolean, TF-IDF, BM25) sharing one index."""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryTerm:
    """An analysed query term and the index fields it may match (None = all fields)."""
    term: str
    fields: tuple = None


def resolve_terms(index, query_terms):
    """Map query terms to (term_id, fields, query_tf); unknown terms are dropped."""
    counts = Counter(query_terms)
    resolved = []
    for qt, qtf in counts.items():
        tid = index.term_id(qt.term)
        if tid is not None:
            resolved.append((tid, qt.fields, qtf))
    return resolved
