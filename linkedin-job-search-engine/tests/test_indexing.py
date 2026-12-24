import numpy as np

from src.indexing.index_builder import IndexBuilder
from src.indexing.index_storage import index_exists, load_index, save_index


def test_collection_statistics(index, docs_df):
    assert index.n_docs == len(docs_df)
    assert list(index.doc_ids) == list(docs_df["job_id"])
    assert index.avgdl > 0
    assert (index.doc_lengths > 0).all()


def test_postings_sorted_and_df(index):
    tid = index.term_id("python")
    docs = index.doc_indices(tid)
    assert list(docs) == sorted(docs)
    assert set(docs) == {0, 1, 2}               # job ids 1, 2, 3
    assert index.df[tid] == 3


def test_weighted_term_frequency(index):
    # "sql" in doc 1: skills (weight 2) + description (weight 1) = 3
    tid = index.term_id("sql")
    docs, tf = index.term_frequencies(tid)
    assert list(docs) == [0] and tf[0] == 3.0
    docs, tf = index.term_frequencies(tid, ("skills",))
    assert tf[0] == 2.0


def test_field_restricted_postings(index):
    tid = index.term_id("intern")
    assert list(index.doc_indices(tid, ("title",))) == [2]
    chicago = index.term_id("chicago")
    assert set(index.doc_indices(chicago, ("location",))) == {0, 3}


def test_company_and_location_keep_literal_and_stemmed_tokens(index):
    assert index.term_id("angeles") is not None
    assert index.term_id("angel") is not None
    assert set(index.doc_indices(index.term_id("angeles"), ("location",))) == {4}
    assert set(index.doc_indices(index.term_id("angel"), ("location",))) == {4}


def test_storage_roundtrip(index, tmp_path):
    save_index(index, tmp_path)
    assert index_exists(tmp_path)
    loaded = load_index(tmp_path)
    assert loaded.n_docs == index.n_docs and loaded.n_terms == index.n_terms
    assert loaded.vocab == index.vocab
    assert np.array_equal(loaded.df, index.df)
    assert np.allclose(loaded.doc_lengths, index.doc_lengths)
    assert np.array_equal(loaded.stats.dates, index.stats.dates)
