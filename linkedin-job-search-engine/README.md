# LinkedIn Job Search Engine Using Information Retrieval Techniques

Project implementing a job search engine over ~124,000 LinkedIn job postings (2023–2024 Kaggle dataset). Users search by keywords, job titles, skills, and locations through a Flask web app.

> **Status:** Project skeleton only. No retrieval algorithms or application logic are implemented yet.

## Retrieval Models
- Boolean Retrieval (AND, OR, NOT)
- TF-IDF with Cosine Similarity
- BM25 Ranking

All three share the same document collection and inverted-index infrastructure.

## Technology Stack
Python 3 · Flask · Pandas, NumPy, SciPy · NLTK, regex · Custom inverted index · SQLite · HTML/CSS/JS/Bootstrap · Matplotlib · Pytest · Git/GitHub

## Directory Structure
```
linkedin-job-search-engine/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── data/            raw/ processed/ indexes/ metadata/
├── src/
│   ├── data_processing/   loader, cleaner, deduplicator, data_joiner
│   ├── preprocessing/     normalizer, tokenizer, stopwords, stemmer, skill_extractor
│   ├── indexing/          inverted_index, index_builder, index_storage, document_stats
│   ├── retrieval/         boolean/ tfidf/ bm25/ search_engine.py
│   ├── evaluation/        metrics, evaluator, visualization, queries.json, relevance_judgments.csv
│   ├── database/          connection, job_repository
│   ├── web/               routes
│   └── utils/             config, logger, helpers
├── templates/       base, index, results, error (.html)
├── static/          css/ js/ images/
├── scripts/         prepare_dataset, build_index, initialize_database, run_evaluation
├── tests/           test_preprocessing, test_indexing, test_boolean, test_tfidf, test_bm25, test_metrics
└── reports/         charts/ evaluation_results/
```

## Module Responsibilities
| Module | Purpose |
|---|---|
| `data/` | Raw, processed, index, and metadata storage (contents git-ignored) |
| `src/data_processing` | Load, clean, join, and deduplicate datasets |
| `src/preprocessing` | Normalize, tokenize, remove stopwords, stem, extract skills |
| `src/indexing` | Build, serialize, and store the inverted index and document statistics |
| `src/retrieval` | Separate Boolean, TF-IDF, and BM25 implementations plus a unified search entry point |
| `src/evaluation` | Evaluation queries, relevance judgments, metrics, visualization |
| `src/database` | SQLite connection and job metadata access |
| `src/web` | Flask routes and request handling |
| `src/utils` | Configuration, logging, shared helpers |
| `templates/`, `static/` | Frontend, kept separate from backend code |
| `scripts/` | Command-line entry points for dataset prep, indexing, DB setup, evaluation |
| `tests/` | Pytest unit tests |
| `reports/` | Generated charts and evaluation results |

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

## Dataset
Download the Kaggle LinkedIn Job Postings (2023–2024) dataset manually and place it in `data/raw/`. It is not tracked by Git.
