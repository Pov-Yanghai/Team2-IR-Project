import math

import numpy as np

from src.retrieval import QueryTerm
from src.retrieval.bm25.ranker import BM25Ranker
from src.retrieval.search_engine import SearchEngine, SearchRequest


def test_bm25_matches_formula(index):
    k1, b = 1.2, 0.75
    ranker = BM25Ranker(index, k1, b)
    terms = ["python", "sql"]
    docs, scores = ranker.score([QueryTerm(t) for t in terms])
    got = dict(zip(docs, scores))
    n, avgdl = index.n_docs, index.avgdl
    w = index.weighted_matrix().tocsc()
    for d in range(index.n_docs):
        expected = 0.0
        for t in terms:
            tid = index.term_id(t)
            df = index.df[tid]
            f = w[tid, d]
            if f > 0:
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                expected += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * index.doc_lengths[d] / avgdl))
        assert math.isclose(got.get(d, 0.0), expected, rel_tol=1e-5, abs_tol=1e-9)


def test_idf_is_positive():
    class Dummy:
        n_docs = 10
    r = BM25Ranker.__new__(BM25Ranker)
    r.index = Dummy()
    assert r.idf(10.0) > 0 and r.idf(1.0) > r.idf(9.0)


def test_length_normalisation_parameter_b(index):
    docs0, s0 = BM25Ranker(index, 1.2, 0.0).score([QueryTerm("python")])
    docs1, s1 = BM25Ranker(index, 1.2, 1.0).score([QueryTerm("python")])
    assert not np.allclose(s0, s1)


def test_bm25_ranking_via_engine(engine):
    res = engine.search(SearchRequest(query="software engineer", method="bm25"))
    assert set(res.job_ids[:2]) == {2, 3}   # both titles match; order depends on length normalisation
    res = engine.search(SearchRequest(title="engineer", method="bm25"))
    assert set(res.job_ids) == {2, 3}                       # title box is restricted to the title field
    res = engine.search(SearchRequest(query="python", title="engineer", method="bm25"))
    assert set(res.job_ids[:2]) == {2, 3} and 1 in set(res.job_ids)


def test_free_text_query_does_not_add_raw_entity_aliases():
    terms = SearchEngine.build_query_terms(SearchRequest(query="Database Administrator"))
    assert [(term.term, term.fields) for term in terms] == [
        ("databas", None), ("administr", None),
    ]


def test_filters_applied_to_candidates(index):
    import pandas as pd
    from src.retrieval.search_engine import SearchEngine
    attrs = pd.DataFrame({"employment_type": ["Full-time", "Full-time", "Internship", "Full-time", "Full-time", "Full-time"],
                          "work_arrangement": ["Remote"] + ["Unspecified"] * 5,
                          "experience_level": ["Entry level"] * 6}, index=pd.Index([1, 2, 3, 4, 5, 6], name="job_id"))
    eng = SearchEngine(index, attrs)
    res = eng.search(SearchRequest(query="python", method="bm25", employment_type="Internship"))
    assert list(res.job_ids) == [3]
    res = eng.search(SearchRequest(query="python", method="boolean", work_arrangement="Remote"))
    assert list(res.job_ids) == [1]
    assert "Full-time" in eng.filter_options["employment_type"]


import math

import numpy as np

def test_empty_query_reports_error(engine):
    assert engine.search(SearchRequest(query="  ")).error

def test_automatic_selection_rules(engine):
    boolean = engine.search(SearchRequest(query="python AND sql", mode="auto"))
    assert boolean.method == "boolean" and boolean.automatic
    assert "operators" in boolean.selection_reason

    phrase = engine.search(SearchRequest(query='"data analyst"', mode="auto"))
    assert phrase.method == "boolean"
    assert "exact phrase" in phrase.selection_reason

    keywords = engine.search(SearchRequest(query="python, sql, analytics", mode="auto"))
    assert keywords.method == "tfidf"

    natural = engine.search(SearchRequest(query="Find a remote Python developer role", mode="auto"))
    assert natural.method == "bm25"
