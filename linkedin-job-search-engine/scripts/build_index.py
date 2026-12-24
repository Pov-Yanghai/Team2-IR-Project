"""Step 2: build and serialise the inverted index from data/processed/jobs.csv."""
import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.indexing.index_builder import IndexBuilder
from src.indexing.index_storage import save_index
from src.retrieval.tfidf.vectorizer import TfidfVectorizer
from src.utils.config import Config
from src.utils.logger import get_logger

log = get_logger("build_index")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(Config.PROCESSED_JOBS_FILE))
    ap.add_argument("--output-dir", default=str(Config.INDEX_DIR))
    ap.add_argument("--sample", type=int, default=0, help="index only a random sample of N postings")
    ap.add_argument("--seed", type=int, default=Config.RANDOM_SEED)
    args = ap.parse_args()

    if not Path(args.input).is_file():
        sys.exit(f"{args.input} not found. Run: python scripts/prepare_dataset.py")
    df = pd.read_csv(args.input, keep_default_na=False, dtype={"listed_date": str})
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=args.seed).reset_index(drop=True)
    start = time.time()
    index = IndexBuilder().build_from_dataframe(df)
    TfidfVectorizer(index).fit()  # pre-compute document vector norms
    save_index(index, args.output_dir)
    log.info("Index saved to %s in %.1f s (%d docs, %d terms)", args.output_dir, time.time() - start,
             index.n_docs, index.n_terms)


if __name__ == "__main__":
    main()
