# LinkedIn Job Search Engine

A course project for Information Web Retrieval Analytics. This Flask application searches a static snapshot of LinkedIn job postings using three information-retrieval methods:

- **BM25** for ranked keyword search
- **TF-IDF** with cosine similarity
- **Boolean retrieval** with `AND`, `OR`, `NOT`, parentheses, and field prefixes

The project does not crawl LinkedIn. The dataset is downloaded separately and is not included in this repository.

## Requirements

- Python 3.10 or later
- The LinkedIn Job Postings 2023–2024 dataset from [Kaggle](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
- Packages listed in `requirements.txt`

## Setup on Windows

Open PowerShell in the project directory. Create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the environment's Python directly instead, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download and extract the Kaggle dataset under `data/raw/`. The required postings file may be named either `postings.csv` or `job_postings.csv`. Supporting files such as `job_skills.csv`, `skills.csv`, `job_industries.csv`, `industries.csv`, `benefits.csv`, and `companies.csv` are loaded automatically when present. They can be in subfolders under `data/raw/`.

Prepare and index the complete available dataset, then start the app:

```powershell
python scripts/prepare_dataset.py
python scripts/build_index.py
python scripts/initialize_database.py
python app.py
```

Open <http://127.0.0.1:5000>. The full pipeline may take several minutes and uses more memory. For development only, a 20,000-posting sample can be prepared with `python scripts/prepare_dataset.py --sample 20000`; that sample will not cover every available posting.

The setup scripts must be run in order:

1. `prepare_dataset.py` loads and cleans CSVs, joins supporting tables, and writes `data/processed/jobs.csv`.
2. `build_index.py` creates the searchable inverted index in `data/indexes/`.
3. `initialize_database.py` creates `data/jobs.db`, which stores job details for search results.

In VS Code on Windows, **Prepare and build search index** processes the complete available dataset. **Prepare development sample** is available separately for a smaller 20,000-posting sample.

## Using the search page

Automatic mode is selected by default. It chooses Boolean retrieval when the query includes `AND`, `OR`, or `NOT`, or a quoted exact phrase; TF-IDF for comma-separated keyword lists; and BM25 for other job searches and natural-language queries. The results page shows the selected model and the reason for the choice. This is a transparent rule-based selector, not a learned classifier.

Choose Manual mode to select BM25, TF-IDF, Boolean Strict, or Boolean Relaxed retrieval yourself. Use the separate title, skills, and location fields or add employment type, work arrangement, and experience filters. Ranked results are ordered by relevance by default and can be sorted newest-first. Boolean results are unranked and always shown newest-first. Results include a relevance score when applicable, description snippets with matching-term highlights, pagination, and links to the source posting when available. The interface displays the total match count; ranked results are limited to the configured `MAX_RESULTS` value (1,000 by default).

Boolean queries support exact quoted phrases, `AND`, `OR`, `NOT`, parentheses, and these field prefixes: `title:`, `skills:`, `location:`, `company:`, and `description:`. For example:

```text
title:developer AND (python OR java) NOT internship
```

An exact phrase can also be used by itself, such as `"data analyst"`. Phrase matching checks the original text stored in `jobs.db` and requires the words to appear contiguously.

`NOT` has the highest precedence, followed by `AND`, then `OR`; adjacent terms are treated as `AND`. Boolean results are unranked and displayed newest first. Since text is stemmed, a field-scoped exclusion such as `NOT title:intern` can be more precise than `NOT intern`.

## Querying the SQLite database

The database contains a `jobs` table. Open `data/jobs.db` with a SQLite viewer, or query it from Python:

```powershell
python -c "import sqlite3; c=sqlite3.connect('data/jobs.db'); print(*c.execute('SELECT title, company_name, location FROM jobs LIMIT 10'), sep='\n'); c.close()"
```

To inspect the table schema in a SQLite client, run:

```sql
PRAGMA table_info(jobs);
```

## Tests

Run the test suite from the project directory:

```powershell
python -m pytest
```

## Evaluation

`src/evaluation/queries.json` contains 25 queries: 10 development queries and 15 test queries. Human relevance judgments are required. The checked-in `src/evaluation/relevance_judgments.csv` may already contain judgments; confirm their human annotation provenance before using them in research results. No relevance grades are generated automatically.

Generate a blind pool only when one does not already exist. Existing pool files are protected from accidental overwrite. Start Flask and open `/evaluation/annotate` to judge one result at a time. The page shows the query and full job description, saves grades immediately into the existing annotation CSV, displays progress, and resumes at the first unjudged item. Grades are `2` (highly relevant), `1` (relevant), and `0` (not relevant). Binary metrics treat grades 1 and 2 as relevant; NDCG uses the graded gains.

```powershell
python scripts/run_evaluation.py --build-pool
python app.py
# Open http://127.0.0.1:5000/evaluation/annotate
```

The CSV can also be annotated manually. Import it after entering grades:

```powershell
python scripts/run_evaluation.py --merge-pool reports/evaluation_results/pool_for_annotation.csv
python scripts/run_evaluation.py --tune
python scripts/run_evaluation.py
```

The merge validates CSV columns, query IDs, database job IDs, and pool pairs. Blank rows are counted and skipped; invalid grades or mismatched IDs produce an error. Existing valid judgments are preserved, and an empty import does not overwrite the judgment file. `pool_sources.csv` identifies which methods retrieved each posting and must not be shown to judges.

The evaluator writes per-query and summary Precision@K, Recall@K, F1@K, MAP, and NDCG@K, plus Wilcoxon signed-rank comparisons and charts under `reports/`. An unjudged query is reported with unavailable (`NaN`) metrics, not as a zero score. For partial annotation, Precision@K is only computed when every top-K result is judged; recall, AP, and NDCG wait until that query's annotation pool is complete. If there are no judgments at all, evaluation stops without replacing existing reports.

Read [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) before judging. To create a separate, blank 20% double-annotation sheet, run `python scripts/annotation_agreement.py --create-sample`; the seeded script refuses to overwrite an existing sheet. After an independent annotator completes it, calculate agreement with `python scripts/annotation_agreement.py --compare reports/evaluation_results/double_annotation_sample.csv`. Cohen's kappa is unavailable until both annotators have graded overlapping pool items. See [`docs/pagerank_hits_analysis.md`](docs/pagerank_hits_analysis.md) for why graph ranking is not used with this dataset.

The current project audit and evidence-based readiness assessment are in [`reports/requirement_compliance.md`](reports/requirement_compliance.md).

Generate a report-ready project summary and data/annotation charts from the current local artifacts with:

```powershell
python scripts/build_project_report.py
```

This writes `reports/project_report.md` and report figures under `reports/charts/` in PNG and vector PDF formats, including dataset counts and quality, query coverage, system architecture, annotation progress, and observed single-run latency. Retrieval comparison figures are meaningful only after the relevance pool is sufficiently annotated; the report labels incomplete metrics as unavailable.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Flask application entry point |
| `src/data_processing/` | CSV loading, joining, cleaning, and deduplication |
| `src/preprocessing/` | Text normalization, tokenization, stemming, stop words, and skill extraction |
| `src/indexing/` | Inverted index construction and serialization |
| `src/retrieval/` | Boolean, TF-IDF, and BM25 search implementations |
| `src/database/` | SQLite schema and job repository |
| `src/web/`, `templates/`, `static/` | Flask routes and browser interface |
| `scripts/` | Dataset, index, database, and evaluation commands |
| `tests/` | Automated tests |
| `data/` | Local source data and generated files; ignored by Git |
| `reports/` | Evaluation outputs |

## Implementation notes and limitations

- The inverted index weights title terms by 3.0, skills by 2.0, company and location by 1.5, and description by 1.0.
- The same preprocessing pipeline is used for documents and queries. The tokenizer preserves terms such as `c++`, `c#`, `.net`, and `node.js`.
- Work arrangement (`Remote`, `Hybrid`, or `Unspecified`) is inferred from posting text and metadata; it may be incorrect and is labeled as derived in the interface.
- Skills are drawn from the dataset mappings and a curated extraction lexicon.
- PageRank and HITS are not implemented because the dataset has no document-to-document link graph.
- Original posting links may no longer be active. Follow the Kaggle dataset's terms of use.
