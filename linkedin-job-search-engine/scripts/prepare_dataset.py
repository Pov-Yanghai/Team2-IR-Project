import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_processing.loader import load_raw_data
from src.data_processing.cleaner import clean_dataframe
from src.data_processing.deduplicator import deduplicate
from src.data_processing.data_joiner import join_job_tables

def main():
	parser = argparse.ArgumentParser(); parser.add_argument("--raw", default="data/raw"); parser.add_argument("--output", default="data/processed/jobs.csv"); args = parser.parse_args()
	raw = load_raw_data(args.raw); postings = deduplicate(clean_dataframe(raw["postings"]))
	frame = join_job_tables(postings, raw); Path(args.output).parent.mkdir(parents=True, exist_ok=True); frame.to_csv(args.output, index=False)

if __name__ == "__main__": main()
