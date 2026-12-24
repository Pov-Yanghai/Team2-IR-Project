import pandas as pd

from src.database.job_repository import JobRepository

import pytest

from src.retrieval.boolean.evaluator import evaluate
from src.retrieval.boolean.parser import And, BooleanSyntaxError, Not, Or, Phrase, Term, parse_boolean
from src.retrieval.search_engine import SearchRequest

def test_quoted_phrase_is_parsed_and_evaluated(index):
    ast = parse_boolean('title:"software engineer"')
    assert isinstance(ast, Phrase)
    assert ast.field == "title"
    assert ast.text == "software engineer"
    assert list(evaluate(ast, index, lambda phrase, field: [1, 2])) == [1, 2]

def test_database_phrase_matching_is_contiguous(tmp_path):
    repository = JobRepository(tmp_path / "jobs.db")
    repository.create_schema()
    repository.insert_jobs(pd.DataFrame([
        {"job_id": 1, "title": "Data Analyst", "description": "Build reports"},
        {"job_id": 2, "title": "Analyst for Data", "description": "Data work for analysts"},
    ]))

    assert repository.find_phrase_job_ids("data analyst", "title") == [1]
    assert repository.find_phrase_job_ids("data analyst") == [1]


def ids(index, expr, default_field=None):
    return {int(index.doc_ids[i]) for i in evaluate(parse_boolean(expr, default_field), index)}


def test_precedence_not_and_or():
    ast = parse_boolean("a OR b AND NOT c")
    assert isinstance(ast, Or)
    assert isinstance(ast.children[1], And) and isinstance(ast.children[1].children[1], Not)


def test_implicit_and_and_fields():
    ast = parse_boolean("title:engineer python")
    assert isinstance(ast, And)
    assert ast.children[0] == Term("engineer", "title")
    assert parse_boolean("title:(java OR python)").children[0].field == "title"


@pytest.mark.parametrize("bad", ["", "(python", "python)", "AND python", "python AND", "foo:bar", "NOT", "title:"])
def test_syntax_errors(bad):
    with pytest.raises(BooleanSyntaxError):
        parse_boolean(bad)


def test_and_or_not(index):
    assert ids(index, "python AND sql") == {1}
    assert ids(index, "java OR sql") == {1, 2}
    assert ids(index, "python AND NOT sql") == {2, 3}
    assert ids(index, "python AND NOT title:intern") == {1, 2}
    assert ids(index, "python sql") == {1}              # implicit AND


def test_parentheses_and_not_only(index):
    assert ids(index, "(java OR sql) AND python") == {1, 2}
    assert ids(index, "NOT python") == {4, 5, 6}


def test_field_queries_and_unstemmed_entities(index):
    assert ids(index, "location:chicago") == {1, 4}
    assert ids(index, "angeles") == {5}                 # unstemmed location token
    assert ids(index, "marketing", "title") == {5}
    assert ids(index, "analyst", "title") == {1}        # description mention of doc 5 excluded


def test_stop_words_are_ignored_and_unknown_terms_empty(index):
    assert ids(index, "nurse in chicago") == {4}
    assert ids(index, "zzzunknown") == set()


def test_engine_boolean_is_unranked_newest_first_and_filters(engine):
    res = engine.search(SearchRequest(query="python", method="boolean"))
    assert not res.ranked and res.scores is None
    assert list(res.job_ids) == [2, 3, 1]               # 2024-03-05, 03-03, 03-01
    assert engine.search(SearchRequest(query="(python", method="boolean")).error


def test_relaxed_variant_is_or(engine):
    res = engine.search(SearchRequest(query="nurse python", method="boolean_relaxed"))
    assert set(res.job_ids) == {1, 2, 3, 4}
