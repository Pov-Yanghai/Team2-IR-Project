import csv
import re

from app import create_app
from src.database.job_repository import JobRepository
from src.retrieval.search_engine import SearchEngine


def make_client(tmp_path, docs_df, index, annotation_pool_path=None):
    db_path = tmp_path / "jobs.db"
    repository = JobRepository(db_path)
    repository.create_schema()
    repository.insert_jobs(docs_df)
    positions = {int(job_id): pos for pos, job_id in enumerate(index.doc_ids)}

    def phrase_matcher(phrase, field):
        return [positions[job_id] for job_id in repository.find_phrase_job_ids(phrase, field)
                if job_id in positions]

    engine = SearchEngine(index, phrase_matcher=phrase_matcher)
    app = create_app({
        "TESTING": True,
        "SEARCH_ENGINE": engine,
        "DATABASE_PATH": str(db_path),
        "RESULTS_PER_PAGE": 2,
    })
    if annotation_pool_path is not None:
        app.config["ANNOTATION_POOL_PATH"] = str(annotation_pool_path)
    return app.test_client()


def test_search_form_defaults_to_automatic(tmp_path, docs_df, index):
    response = make_client(tmp_path, docs_df, index).get("/")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'id="mode-auto"' in page
    assert 'id="mode-auto" value="auto" autocomplete="off" checked' in page


def test_automatic_phrase_search_uses_database_and_explains_selection(tmp_path, docs_df, index):
    client = make_client(tmp_path, docs_df, index)
    response = client.get('/search?q="software+engineer"&mode=auto')
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Automatically selected: <strong>Boolean Strict (AND / OR / NOT)</strong>" in page
    assert "2 matching jobs" in page
    assert "Software Engineer" in page


def test_manual_tfidf_and_sort_state_reach_results(tmp_path, docs_df, index):
    client = make_client(tmp_path, docs_df, index)
    response = client.get("/search?q=python&mode=manual&method=tfidf&sort=newest")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Manual search with <strong>TF-IDF (cosine)</strong>" in page
    assert 'option value="newest" selected' in page
    assert "Relevance" in page


def test_manual_boolean_relaxed_is_available_and_dispatched(tmp_path, docs_df, index):
    client = make_client(tmp_path, docs_df, index)
    response = client.get("/search?q=python+nurse&mode=manual&method=boolean_relaxed")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Manual search with <strong>Boolean Relaxed (OR terms)</strong>" in page
    assert "4 matching jobs" in page


def test_unknown_search_term_shows_clear_no_results_state(tmp_path, docs_df, index):
    client = make_client(tmp_path, docs_df, index)
    response = client.get("/search?q=zzqxvplmoknijbuhvygctfxrd&mode=manual&method=bm25")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "0 matching jobs" in page
    assert "No matching jobs found" in page


def test_annotation_saves_grade_and_resumes_at_first_unjudged(tmp_path, docs_df, index):
    pool_path = tmp_path / "pool_for_annotation.csv"
    fields = ["query_id", "query_text", "job_id", "title", "company_name", "location",
              "employment_type", "description_excerpt", "relevance"]
    with pool_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for job_id in (1, 2):
            writer.writerow({"query_id": "Q01", "query_text": "data analyst", "job_id": job_id,
                             "title": "", "company_name": "", "location": "", "employment_type": "",
                             "description_excerpt": "", "relevance": ""})
    with pool_path.with_name("pool_sources.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["query_id", "job_id", "methods"])
        writer.writeheader()
        for job_id in (1, 2):
            writer.writerow({"query_id": "Q01", "job_id": job_id, "methods": "bm25"})

    client = make_client(tmp_path, docs_df, index, annotation_pool_path=pool_path)
    response = client.get("/evaluation/annotate")
    page = response.get_data(as_text=True)
    csrf_token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)

    assert response.status_code == 200
    assert "Overall: 0 / 2 judged" in page
    assert "Relevant" in page
    assert "Partially relevant" not in page
    assert "Analyze business data with SQL and Python." in page

    response = client.post("/evaluation/annotate", data={
        "csrf_token": csrf_token, "index": "0", "action": "save_next", "relevance": "2",
    }, follow_redirects=True)
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Overall: 1 / 2 judged" in page
    assert "Q01: 1 / 2 judged" in page
    assert "Job ID 2" in page
    with pool_path.open("r", encoding="utf-8", newline="") as source:
        saved = list(csv.DictReader(source))
    assert saved[0]["relevance"] == "2"
    assert saved[1]["relevance"] == ""

    resumed_page = make_client(tmp_path, docs_df, index, annotation_pool_path=pool_path).get(
        "/evaluation/annotate").get_data(as_text=True)
    assert "Overall: 1 / 2 judged" in resumed_page
    assert "Job ID 2" in resumed_page


def test_annotation_keeps_distinct_queries_and_duplicate_job_ids_separate(tmp_path, docs_df, index):
    pool_path = tmp_path / "pool_for_annotation.csv"
    fields = ["query_id", "query_text", "job_id", "title", "company_name", "location",
              "employment_type", "description_excerpt", "relevance"]
    entries = [
        ("Q01", 1, "data analyst", ""),
        ("Q02", 1, "registered nurse", ""),
        ("Q03", 2, "software engineer", ""),
    ]
    with pool_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for query_id, job_id, query_text, relevance in entries:
            writer.writerow({"query_id": query_id, "query_text": query_text, "job_id": job_id,
                             "title": "", "company_name": "", "location": "", "employment_type": "",
                             "description_excerpt": "", "relevance": relevance})
    with pool_path.with_name("pool_sources.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["query_id", "job_id", "methods"])
        writer.writeheader()
        for query_id, job_id, _, _ in entries:
            writer.writerow({"query_id": query_id, "job_id": job_id, "methods": "bm25"})

    client = make_client(tmp_path, docs_df, index, annotation_pool_path=pool_path)

    for query_id, job_id, query_text, _ in entries:
        response = client.get(f"/evaluation/annotate?query_id={query_id}&index=0")
        page = response.get_data(as_text=True)
        assert response.status_code == 200
        assert query_text in page
        assert f"Job ID {job_id}" in page
        assert f"{query_id} · {query_text}" in page

    q2_response = client.get("/evaluation/annotate?query_id=Q02&index=0")
    csrf_token = re.search(r'name="csrf_token" value="([^"]+)"', q2_response.get_data(as_text=True)).group(1)
    response = client.post("/evaluation/annotate", data={
        "csrf_token": csrf_token, "query_id": "Q02", "index": "0", "action": "skip",
    }, follow_redirects=True)
    assert response.status_code == 200
    assert "registered nurse" in response.get_data(as_text=True)

    q3_response = client.get("/evaluation/annotate?query_id=Q03&index=0")
    csrf_token = re.search(r'name="csrf_token" value="([^"]+)"', q3_response.get_data(as_text=True)).group(1)
    response = client.post("/evaluation/annotate", data={
        "csrf_token": csrf_token, "query_id": "Q03", "index": "0", "action": "save_next", "relevance": "0",
    }, follow_redirects=True)
    assert response.status_code == 200
    with pool_path.open("r", encoding="utf-8", newline="") as source:
        saved = list(csv.DictReader(source))
    assert saved[0]["relevance"] == ""
    assert saved[1]["relevance"] == ""
    assert saved[2]["relevance"] == "0"


def test_duplicate_job_across_queries_loads_independent_previous_grades(tmp_path, docs_df, index):
    pool_path = tmp_path / "pool_for_annotation.csv"
    fields = ["query_id", "query_text", "job_id", "title", "company_name", "location",
              "employment_type", "description_excerpt", "relevance"]
    entries = [("Q01", 1, "data analyst", "2"), ("Q02", 1, "registered nurse", "1")]
    with pool_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for query_id, job_id, query_text, relevance in entries:
            writer.writerow({"query_id": query_id, "query_text": query_text, "job_id": job_id,
                             "title": "", "company_name": "", "location": "", "employment_type": "",
                             "description_excerpt": "", "relevance": relevance})
    with pool_path.with_name("pool_sources.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["query_id", "job_id", "methods"])
        writer.writeheader()
        for query_id, job_id, _, _ in entries:
            writer.writerow({"query_id": query_id, "job_id": job_id, "methods": "bm25"})

    client = make_client(tmp_path, docs_df, index, annotation_pool_path=pool_path)
    q1 = client.get("/evaluation/annotate?query_id=Q01&index=0").get_data(as_text=True)
    q2 = client.get("/evaluation/annotate?query_id=Q02&index=0").get_data(as_text=True)
    assert 'value="2" checked' in q1
    assert 'value="1" checked' in q2
