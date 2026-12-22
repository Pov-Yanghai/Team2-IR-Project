import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.database.connection import get_connection
from src.database.job_repository import JobRepository

def main():
	parser = argparse.ArgumentParser(); parser.add_argument("--input", default="data/processed/jobs.csv"); parser.add_argument("--database", default="data/jobs.sqlite3"); args = parser.parse_args()
	repository = JobRepository(get_connection(args.database)); repository.upsert_dataframe(pd.read_csv(args.input))

if __name__ == "__main__": main()
