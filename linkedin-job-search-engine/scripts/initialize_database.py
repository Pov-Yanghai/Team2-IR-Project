"""Step 3: create the SQLite metadata store from data/processed/jobs.csv."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.database.job_repository import JobRepository
from src.utils.config import Config
from src.utils.logger import get_logger

log = get_logger("initialize_database")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(Config.PROCESSED_JOBS_FILE))
    ap.add_argument("--db", default=str(Config.DATABASE_PATH))
    ap.add_argument("--keep", action="store_true", help="do not drop the existing table first")
    args = ap.parse_args()

    if not Path(args.input).is_file():
        sys.exit(f"{args.input} not found. Run: python scripts/prepare_dataset.py")
    df = pd.read_csv(args.input, keep_default_na=False, na_values=[""],
                     dtype={"listed_date": str, "skills": str, "industries": str, "benefits": str})
    repo = JobRepository(args.db)
    repo.create_schema(drop=not args.keep)
    n = repo.insert_jobs(df)
    log.info("Inserted %d jobs into %s (table now has %d rows)", n, args.db, repo.count())


if __name__ == "__main__":
    main()
