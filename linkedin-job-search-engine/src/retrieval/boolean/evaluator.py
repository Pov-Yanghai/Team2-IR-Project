"""Evaluate Boolean ASTs against the inverted index using sorted-array set operations."""
import numpy as np

from src.preprocessing import ENTITY_FIELDS, query_tokens, stem_token
from src.retrieval.boolean.parser import And, BooleanSyntaxError, Not, Or, Phrase, Term

_EMPTY = np.empty(0, dtype=np.int32)


def _token_docs(raw, fld, index):
    """Documents matching one raw token, using the same analysis as indexing."""
    stem = stem_token(raw)
    parts = []
    if fld is None:
        tid = index.term_id(stem)
        if tid is not None:
            parts.append(index.doc_indices(tid))
        if raw != stem:  # company / location tokens are stored unstemmed
            tid = index.term_id(raw)
            if tid is not None:
                parts.append(index.doc_indices(tid, ENTITY_FIELDS))
    else:
        tid = index.term_id(raw if fld in ENTITY_FIELDS else stem)
        if tid is not None:
            parts.append(index.doc_indices(tid, (fld,)))
    if not parts:
        return _EMPTY
    return parts[0] if len(parts) == 1 else np.union1d(parts[0], parts[1])


def _eval_term(node, index):
    tokens = query_tokens(node.word)
    if not tokens:  # stop word: ignored
        return None
    result = _token_docs(tokens[0], node.field, index)
    for tok in tokens[1:]:
        result = np.intersect1d(result, _token_docs(tok, node.field, index), assume_unique=True)
    return result


def _eval(node, index, phrase_matcher=None):
    if node is None:
        return None
    if isinstance(node, Term):
        return _eval_term(node, index)
    if isinstance(node, Phrase):
        if phrase_matcher is None:
            raise BooleanSyntaxError("Quoted exact phrases require the job database to be available.")
        return np.asarray(phrase_matcher(node.text, node.field), dtype=np.int32)
    if isinstance(node, Not):
        inner = _eval(node.child, index, phrase_matcher)
        return None if inner is None else np.setdiff1d(index.all_doc_indices(), inner, assume_unique=True)
    if isinstance(node, Or):
        parts = [r for r in (_eval(c, index, phrase_matcher) for c in node.children) if r is not None]
        if not parts:
            return None
        return np.unique(np.concatenate(parts)) if len(parts) > 1 else parts[0]
    if isinstance(node, And):
        positives, negatives = [], []
        for child in node.children:
            if isinstance(child, Not):
                r = _eval(child.child, index, phrase_matcher)
                if r is not None:
                    negatives.append(r)
            else:
                r = _eval(child, index, phrase_matcher)
                if r is not None:
                    positives.append(r)
        if not positives and not negatives:
            return None
        if positives:
            positives.sort(key=len)
            result = positives[0]
            for r in positives[1:]:
                if len(result) == 0:
                    break
                result = np.intersect1d(result, r, assume_unique=True)
        else:
            result = index.all_doc_indices()
        for r in negatives:
            result = np.setdiff1d(result, r, assume_unique=True)
        return result
    raise TypeError(f"Unknown node type: {type(node)!r}")


def evaluate(node, index, phrase_matcher=None):
    """Return the sorted array of matching document indices (empty if nothing matches)."""
    result = _eval(node, index, phrase_matcher)
    return _EMPTY if result is None else np.asarray(result, dtype=np.int32)


def positive_words(node):
    """Words of the expression that are not under NOT (used for snippet highlighting)."""
    if node is None:
        return []
    if isinstance(node, (Term, Phrase)):
        return [node.word] if isinstance(node, Term) else query_tokens(node.text)
    if isinstance(node, Not):
        return []
    return [w for child in node.children for w in positive_words(child)]
