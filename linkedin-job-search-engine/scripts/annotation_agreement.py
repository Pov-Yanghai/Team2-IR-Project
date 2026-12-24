"""Prepare a blind double-annotation sample or calculate inter-annotator agreement."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.evaluation.agreement import agreement_report, double_annotation_sample
from src.utils.config import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create-sample", action="store_true",
                        help="write a blank 20%% sample for an independent second annotator")
    parser.add_argument("--compare", metavar="SECONDARY_CSV",
                        help="compare completed second-annotator labels with the primary pool")
    parser.add_argument("--pool", default="reports/evaluation_results/pool_for_annotation.csv")
    parser.add_argument("--output", default="reports/evaluation_results/double_annotation_sample.csv")
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=Config.RANDOM_SEED)
    args = parser.parse_args()
    if args.create_sample == bool(args.compare):
        parser.error("choose exactly one of --create-sample or --compare SECONDARY_CSV")

    pool = pd.read_csv(args.pool, keep_default_na=False)
    if args.create_sample:
        output = Path(args.output)
        if output.exists():
            parser.error(f"Refusing to overwrite existing double-annotation sheet: {output}")
        sample = double_annotation_sample(pool, args.fraction, args.seed)
        output.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(output, index=False)
        print(f"Created {len(sample)} ungraded items at {output} (seed={args.seed}).")
        return

    secondary_path = Path(args.compare)
    if not secondary_path.is_file():
        parser.error(f"Second-annotator CSV not found: {secondary_path}")
    secondary = pd.read_csv(secondary_path, keep_default_na=False)
    result = agreement_report(pool, secondary)
    if result["cohens_kappa"] is None:
        print("No overlapping completed judgments yet; Cohen's kappa is unavailable.")
    else:
        print(f"Items compared: {result['items_compared']}")
        print(f"Cohen's kappa: {result['cohens_kappa']:.4f}")


if __name__ == "__main__":
    main()
