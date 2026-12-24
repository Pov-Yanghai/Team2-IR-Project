import pandas as pd
import pytest

from src.evaluation.agreement import agreement_report, double_annotation_sample


def test_double_annotation_sample_is_reproducible_blank_and_20_percent():
    pool = pd.DataFrame({"query_id": ["q"] * 11, "job_id": range(11),
                         "relevance": [2] * 11, "title": ["role"] * 11})
    first = double_annotation_sample(pool, seed=7)
    second = double_annotation_sample(pool, seed=7)

    assert len(first) == 3
    assert first["job_id"].tolist() == second["job_id"].tolist()
    assert first["relevance"].eq("").all()
    assert first["title"].eq("role").all()


def test_agreement_report_uses_only_completed_overlapping_pairs():
    primary = pd.DataFrame({"query_id": ["q", "q"], "job_id": [1, 2], "relevance": [2, 1]})
    secondary = pd.DataFrame({"query_id": ["q", "q"], "job_id": [1, 3], "relevance": [2, 0]})

    assert agreement_report(primary, secondary) == {"items_compared": 1, "cohens_kappa": 1.0}


def test_agreement_rejects_invalid_grades_and_duplicate_pairs():
    primary = pd.DataFrame({"query_id": ["q"], "job_id": [1], "relevance": [3]})
    with pytest.raises(ValueError, match="grades outside"):
        agreement_report(primary, primary)
    with pytest.raises(ValueError, match="grades outside"):
        agreement_report(primary.assign(relevance="unknown"), primary.assign(relevance="unknown"))

    duplicate = pd.concat([primary.assign(relevance=1), primary.assign(relevance=0)])
    with pytest.raises(ValueError, match="duplicate"):
        agreement_report(duplicate, duplicate)
