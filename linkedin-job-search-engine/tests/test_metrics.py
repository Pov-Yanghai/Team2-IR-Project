import math

import pytest

from src.evaluation import metrics as M

# Worked example from the proposal: 8 relevant in pool (three grade 2, five grade 1)
GRADES = [2, 1, 0, 1, 0, 0, 2, 0, 1, 0]
POOL = [2, 2, 2, 1, 1, 1, 1, 1] + [0] * 10


def test_worked_example():
    p = M.precision_at_k(GRADES, 10)
    r = M.recall_at_k(GRADES, 10, 8)
    assert p == pytest.approx(0.5)
    assert r == pytest.approx(0.625)
    assert M.f1(p, r) == pytest.approx(0.556, abs=1e-3)
    assert M.average_precision(GRADES, 8, 10) == pytest.approx(0.485, abs=1e-3)
    assert M.dcg_at_k(GRADES, 10) == pytest.approx(5.363, abs=1e-3)
    assert M.dcg_at_k(sorted(POOL, reverse=True), 10) == pytest.approx(8.215, abs=1e-3)
    assert M.ndcg_at_k(GRADES, 10, POOL) == pytest.approx(0.653, abs=1e-3)


def test_edge_cases():
    assert M.recall_at_k([1], 10, 0) == 0.0
    assert M.f1(0, 0) == 0.0
    assert M.average_precision([0, 0], 0) == 0.0
    assert M.ndcg_at_k([1, 2], 2, []) == 0.0
    assert M.precision_at_k([1], 10) == pytest.approx(0.1)  # fewer than k retrieved


def test_perfect_ranking_has_ndcg_one():
    assert M.ndcg_at_k([2, 1, 0], 3, [2, 1, 0]) == pytest.approx(1.0)


def test_cohens_kappa():
    assert M.cohens_kappa([0, 1, 2, 1], [0, 1, 2, 1]) == pytest.approx(1.0)
    assert M.cohens_kappa([0, 1, 0, 1], [1, 0, 1, 0]) == pytest.approx(-1.0)
    assert math.isfinite(M.cohens_kappa([0, 1, 1, 2], [0, 1, 2, 2]))
    with pytest.raises(ValueError):
        M.cohens_kappa([1], [1, 2])


def test_evaluator_end_to_end(engine):
    from src.evaluation.evaluator import Evaluator
    queries = [{"id": "T1", "text": "data analyst", "category": "title", "split": "test"}]
    judgments = {"T1": {1: 2, 5: 1, 4: 0, 2: 0, 3: 0, 6: 0}}
    ev = Evaluator(engine, queries, judgments, k=10, pool_sizes={"T1": 6})
    df = ev.evaluate()
    row = df[df.method == "bm25"].iloc[0]
    assert row.n_returned >= 2 and row.n_relevant_in_pool == 2
    assert row.precision == pytest.approx(0.2) and row.recall == pytest.approx(1.0) and row.ndcg > 0.9
    assert set(df.method) == {"boolean_strict", "boolean_relaxed", "tfidf", "bm25"}
    assert ev.summarize(df, "test").loc["bm25", "recall"] == pytest.approx(1.0)


def test_unjudged_query_metrics_are_unavailable_not_zero(engine):
    from src.evaluation.evaluator import Evaluator
    query = {"id": "T2", "text": "python", "category": "skill", "split": "test"}
    evaluator = Evaluator(engine, [query], {}, k=10, pool_sizes={"T2": 4})
    result = evaluator.evaluate_query(query, "bm25")

    assert result["judgment_status"] == "unjudged"
    assert result["judgment_coverage"] == 0
    assert math.isnan(result["precision"])
    assert math.isnan(result["recall"])
    assert math.isnan(result["ndcg"])
    summary = evaluator.summarize(evaluator.evaluate(), "test")
    assert summary.loc["bm25", "queries_with_judgments"] == 0
    assert summary.loc["bm25", "queries_without_judgments"] == 1
