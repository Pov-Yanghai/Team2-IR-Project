import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.indexing.index_builder import build_index
from src.retrieval.search_engine import SearchEngine
from src.evaluation.evaluator import evaluate

def main():
	parser = argparse.ArgumentParser(); parser.add_argument("--input", default="data/processed/jobs.csv"); parser.add_argument("--queries", default="src/evaluation/queries.json"); args = parser.parse_args()
	index, _ = build_index(pd.read_csv(args.input)); engine = SearchEngine(index); queries = json.loads(Path(args.queries).read_text())
	print(json.dumps({query: [item[0] for item in engine.search(query)] for query in queries}, indent=2))

if __name__ == "__main__": main()
