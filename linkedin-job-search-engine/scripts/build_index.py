import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.indexing.index_builder import build_index
from src.indexing.index_storage import save_index

def main():
	parser = argparse.ArgumentParser(); parser.add_argument("--input", default="data/processed/jobs.csv"); parser.add_argument("--output", default="data/indexes/index.json"); args = parser.parse_args()
	index, stats = build_index(pd.read_csv(args.input)); save_index(index, stats, args.output)

if __name__ == "__main__": main()
