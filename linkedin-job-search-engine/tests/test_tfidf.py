import math

import numpy as np

from src.retrieval import QueryTerm
from src.retrieval.search_engine import SearchRequest
from src.retrieval.tfidf.cosine_similarity import TfidfRanker
from src.retrieval.tfidf.vectorizer import TfidfVectorizer


def test_idf_formula(index):
    vec = TfidfVectorizer(index)
    tid = index.term_id("python")
    assert math.isclose(vec.idf[tid], math.log10(index.n_docs / 3))


def test_cosine_matches_manual_computation(index):
    ranker = TfidfRanker(index)
    docs, scores = ranker.score([QueryTerm("sql"), QueryTerm("python")])
    vec = ranker.vectorizer
    # manual cosine for document index 0
    w = index.weighted_matrix().tocsc()
    col = w[:, 0]
    d_weights = {t: (1 + math.log10(v)) * vec.idf[t] for t, v in zip(col.indices, col.data)}
    d_norm = math.sqrt(sum(x * x for x in d_weights.values()))
    q = {index.term_id(t): vec.idf[index.term_id(t)] for t in ("sql", "python")}  # qtf = 1
    q_norm = math.sqrt(sum(x * x for x in q.values()))
    expected = sum(q[t] * d_weights.get(t, 0) for t in q) / (q_norm * d_norm)
    got = dict(zip(docs, scores))[0]
    assert math.isclose(got, expected, rel_tol=1e-6)


def test_scores_bounded_and_only_matching_docs(index):
    docs, scores = TfidfRanker(index).score([QueryTerm("python")])
    assert set(docs) == {0, 1, 2}
    assert (scores >= 0).all() and (scores <= 1.0 + 1e-9).all()


def test_title_match_outranks_description_mention(engine):
    res = engine.search(SearchRequest(query="data analyst", method="tfidf"))
    assert list(res.job_ids)[:2] == [1, 5]              # title match first, description mention second
    assert res.ranked and res.scores[0] >= res.scores[1]


def test_location_and_unknown_terms(engine):
    res = engine.search(SearchRequest(query="nurse Chicago", method="tfidf"))
    assert res.job_ids[0] == 4
    assert engine.search(SearchRequest(query="zzzunknown", method="tfidf")).total == 0


def test_norms_are_precomputed_and_cached(index):
    TfidfVectorizer(index).fit()
    assert index.tfidf_norms is not None and len(index.tfidf_norms) == index.n_docs
    assert np.all(index.tfidf_norms >= 0)
