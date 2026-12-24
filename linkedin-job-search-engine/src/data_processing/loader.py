"""Load the raw Kaggle CSV files (located by file name anywhere under the raw data directory)."""
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)

TABLE_FILES = {
    "postings": ("job_postings.csv", "postings.csv"),
    "job_skills": "job_skills.csv",
    "skills_map": "skills.csv",
    "job_industries": "job_industries.csv",
    "industries_map": "industries.csv",
    "benefits": "benefits.csv",
    "companies": "companies.csv",
}
REQUIRED = {"postings"}


def find_file(raw_dir, filename):
    raw_dir = Path(raw_dir)
    direct = raw_dir / filename
    if direct.is_file():
        return direct
    matches = sorted(raw_dir.rglob(filename))
    return matches[0] if matches else None


def read_csv(path):
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


def load_raw_tables(raw_dir):
    """Return a dict of DataFrames (None for optional tables that are missing)."""
    raw_dir = Path(raw_dir)
    tables = {}
    for key, filenames in TABLE_FILES.items():
        filenames = (filenames,) if isinstance(filenames, str) else filenames
        path = None
        for filename in filenames:
            path = find_file(raw_dir, filename)
            if path is not None:
                break
        if path is None:
            if key in REQUIRED:
                raise FileNotFoundError(
                    f"Required file '{' or '.join(filenames)}' not found under {raw_dir}. "
                    "Download the Kaggle dataset 'arshkon/linkedin-job-postings' and extract it there."
                )
            log.warning("Optional file %s not found; continuing without it.", " or ".join(filenames))
            tables[key] = None
            continue
        tables[key] = read_csv(path)
        log.info("Loaded %-16s %8d rows  (%s)", key, len(tables[key]), path.relative_to(raw_dir) if raw_dir in path.parents else path)
    return tables
