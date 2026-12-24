import csv

import pytest

from src.database.job_repository import JobRepository
from src.evaluation.annotation import AnnotationFileError
from src.evaluation.evaluator import load_judgments, merge_judgments


POOL_HEADERS = [
    "query_id", "query_text", "job_id", "title", "company_name", "location",
    "employment_type", "description_excerpt", "relevance",
]


def write_pool(path, entries, docs_df):
    repository = JobRepository(path.parent / "jobs.db")
    repository.create_schema()
    repository.insert_jobs(docs_df)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=POOL_HEADERS)
        writer.writeheader()
        for query_id, job_id, relevance in entries:
            writer.writerow({
                "query_id": query_id,
                "query_text": "data analyst",
                "job_id": job_id,
                "title": "",
                "company_name": "",
                "location": "",
                "employment_type": "",
                "description_excerpt": "",
                "relevance": relevance,
            })
    source_path = path.with_name("pool_sources.csv")
    with source_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["query_id", "job_id", "methods"])
        writer.writeheader()
        for query_id, job_id, _ in entries:
            writer.writerow({"query_id": query_id, "job_id": job_id, "methods": "bm25"})
    return repository.db_path


def test_merge_imports_zero_grade_skips_blank_and_preserves_old(tmp_path, docs_df):
    pool_path = tmp_path / "pool_for_annotation.csv"
    db_path = write_pool(pool_path, [("Q01", 1, "0"), ("Q01", 2, "")], docs_df)
    judgments_path = tmp_path / "relevance_judgments.csv"
    judgments_path.write_text("query_id,job_id,relevance\nQ02,2,1\n", encoding="utf-8")

    result = merge_judgments(pool_path, judgments_path, db_path=db_path)

    assert result.imported == 1
    assert result.updated == 0
    assert result.skipped_unjudged == 1
    assert result.total == 2
    assert load_judgments(judgments_path) == {"Q01": {1: 0}, "Q02": {2: 1}}

    again = merge_judgments(pool_path, judgments_path, db_path=db_path)
    assert again.total == 2
    assert again.updated == 1
    assert len(judgments_path.read_text(encoding="utf-8").splitlines()) == 3


def test_merge_empty_pool_does_not_replace_existing_judgments(tmp_path, docs_df):
    pool_path = tmp_path / "pool_for_annotation.csv"
    db_path = write_pool(pool_path, [("Q01", 1, ""), ("Q01", 2, "")], docs_df)
    judgments_path = tmp_path / "relevance_judgments.csv"
    original = "query_id,job_id,relevance\nQ02,2,2\n"
    judgments_path.write_text(original, encoding="utf-8")

    result = merge_judgments(pool_path, judgments_path, db_path=db_path)

    assert result.imported == 0
    assert result.skipped_unjudged == 2
    assert judgments_path.read_text(encoding="utf-8") == original


def test_merge_rejects_bad_grade_and_wrong_pair(tmp_path, docs_df):
    pool_path = tmp_path / "pool_for_annotation.csv"
    db_path = write_pool(pool_path, [("Q01", 1, "3")], docs_df)
    with pytest.raises(AnnotationFileError, match="must be blank or exactly 0, 1, or 2"):
        merge_judgments(pool_path, tmp_path / "judgments.csv", db_path=db_path)

    write_pool(pool_path, [("Q01", 4, "1")], docs_df)
    with pool_path.with_name("pool_sources.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["query_id", "job_id", "methods"])
        writer.writeheader()
        writer.writerow({"query_id": "Q01", "job_id": 1, "methods": "bm25"})
    with pytest.raises(AnnotationFileError, match="not in the generated annotation pool"):
        merge_judgments(pool_path, tmp_path / "judgments.csv", db_path=db_path)


def test_merge_rejects_unknown_query_id(tmp_path, docs_df):
    pool_path = tmp_path / "pool_for_annotation.csv"
    db_path = write_pool(pool_path, [("BAD", 1, "1")], docs_df)

    with pytest.raises(AnnotationFileError, match="Unknown query_id"):
        merge_judgments(pool_path, tmp_path / "judgments.csv", db_path=db_path)


def test_load_judgments_rejects_duplicate_pair_even_when_grade_matches(tmp_path):
    path = tmp_path / "judgments.csv"
    path.write_text(
        "query_id,job_id,relevance\nQ01,1,2\nQ01,1,2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate judgment"):
        load_judgments(path)
