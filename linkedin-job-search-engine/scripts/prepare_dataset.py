"""Step 1: load, join, clean and de-duplicate the Kaggle CSVs -> data/processed/jobs.csv."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_processing.cleaner import clean_postings, select_final_columns
from src.data_processing.data_joiner import attach_skills, join_tables
from src.data_processing.deduplicator import deduplicate
from src.data_processing.loader import load_raw_tables
from src.utils.config import Config
from src.utils.helpers import ensure_dir
from src.utils.logger import get_logger

log = get_logger("prepare_dataset")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default=str(Config.RAW_DATA_DIR))
    ap.add_argument("--output", default=str(Config.PROCESSED_JOBS_FILE))
    ap.add_argument("--sample", type=int, default=0, help="keep a random sample of N postings (e.g. 20000 for development)")
    ap.add_argument("--seed", type=int, default=Config.RANDOM_SEED)
    args = ap.parse_args()

    tables = load_raw_tables(args.raw_dir)
    joined, join_report = join_tables(tables)
    cleaned, clean_report = clean_postings(joined)
    deduped, dup_log, dup_report = deduplicate(cleaned)
    if args.sample and args.sample < len(deduped):
        deduped = deduped.sample(args.sample, random_state=args.seed).sort_index()
        log.info("Random sample of %d postings kept (seed=%d)", len(deduped), args.seed)
    final = select_final_columns(attach_skills(deduped))

    out = Path(args.output)
    ensure_dir(out.parent)
    final.to_csv(out, index=False)
    meta_dir = ensure_dir(Config.METADATA_DIR)
    dup_log.to_csv(meta_dir / "duplicate_log.csv", index=False)
    missing = {c: round(float((final[c].isna() | (final[c].astype(str) == "")).mean()), 4) for c in final.columns}
    report = {"join": join_report, "cleaning": clean_report, "deduplication": dup_report,
              "final_rows": len(final), "missing_rate": missing,
              "employment_types": final["employment_type"].value_counts().to_dict(),
              "work_arrangement": final["work_arrangement"].value_counts().to_dict()}
    (meta_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %d postings to %s", len(final), out)


if __name__ == "__main__":
    main()
