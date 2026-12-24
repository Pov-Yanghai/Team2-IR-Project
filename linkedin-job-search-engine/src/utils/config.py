"""Central configuration. Values come from environment variables (.env) with safe defaults."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional at runtime
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env(name, default, cast=str):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return cast(value)
    except ValueError:
        return default


def _path(name, default):
    value = _env(name, default)
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class Config:
    # Flask
    SECRET_KEY = _env("SECRET_KEY", "dev-secret-change-me")
    DEBUG = _env("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
    HOST = _env("HOST", "127.0.0.1")
    PORT = _env("PORT", 5000, int)

    # Paths
    PROJECT_ROOT = PROJECT_ROOT
    RAW_DATA_DIR = _path("RAW_DATA_DIR", "data/raw")
    PROCESSED_DATA_DIR = _path("PROCESSED_DATA_DIR", "data/processed")
    INDEX_DIR = _path("INDEX_DIR", "data/indexes")
    METADATA_DIR = _path("METADATA_DIR", "data/metadata")
    DATABASE_PATH = _path("DATABASE_PATH", "data/jobs.db")
    PROCESSED_JOBS_FILE = PROCESSED_DATA_DIR / "jobs.csv"
    QUERIES_FILE = PROJECT_ROOT / "src" / "evaluation" / "queries.json"
    JUDGMENTS_FILE = PROJECT_ROOT / "src" / "evaluation" / "relevance_judgments.csv"
    REPORTS_DIR = PROJECT_ROOT / "reports"

    # Logging / UI
    LOG_LEVEL = _env("LOG_LEVEL", "INFO")
    RESULTS_PER_PAGE = _env("RESULTS_PER_PAGE", 10, int)
    MAX_RESULTS = _env("MAX_RESULTS", 1000, int)

    # Retrieval parameters
    FIELD_WEIGHTS = {"title": 3.0, "skills": 2.0, "company": 1.5, "location": 1.5, "description": 1.0}
    BM25_K1 = _env("BM25_K1", 1.2, float)
    BM25_B = _env("BM25_B", 0.75, float)
    RANDOM_SEED = _env("RANDOM_SEED", 42, int)
