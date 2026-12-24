"""Step 4: pooling, judgment import, BM25 tuning and the final method comparison."""
import argparse
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.database.job_repository import JobRepository
from src.evaluation.annotation import AnnotationFileError, read_pool
from src.evaluation.evaluator import Evaluator, load_judgments, load_queries, merge_judgments
from src.evaluation.visualization import plot_category_metric, plot_method_comparison
from src.retrieval.search_engine import SearchEngine
from src.utils.config import Config
from src.utils.helpers import ensure_dir
from src.utils.logger import get_logger

log = get_logger("run_evaluation")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=10, help="cutoff for all metrics")
    ap.add_argument("--build-pool", action="store_true", help="write the blind annotation sheet and exit")
    ap.add_argument("--pool-depth", type=int, default=15, help="top-N per method merged into the pool")
    ap.add_argument("--merge-pool", metavar="CSV", help="merge a completed annotation sheet into relevance_judgments.csv")
    ap.add_argument("--tune", action="store_true", help="grid-search BM25 k1/b on the development queries")
    ap.add_argument("--index-dir", default=str(Config.INDEX_DIR))
    ap.add_argument("--db", default=str(Config.DATABASE_PATH))
    args = ap.parse_args()

    out_dir = ensure_dir(Config.REPORTS_DIR / "evaluation_results")
    charts_dir = ensure_dir(Config.REPORTS_DIR / "charts")

    if args.merge_pool:
        try:
            summary = merge_judgments(args.merge_pool, db_path=args.db)
        except (AnnotationFileError, OSError, ValueError) as exc:
            log.error("Judgment import failed: %s", exc)
            return 2
        if summary.imported == 0 and summary.updated == 0:
            log.warning("Imported no judgments: %d annotation rows are still blank. Existing judgments were left unchanged.",
                        summary.skipped_unjudged)
        else:
            log.info("Imported %d new, updated %d, preserved %d existing judgments; skipped %d blank rows. Total: %d.",
                     summary.imported, summary.updated, summary.total - summary.imported, summary.skipped_unjudged,
                     summary.total)
        return 0

    repo = JobRepository(args.db)
    engine = SearchEngine.from_paths(args.index_dir, args.db)
    queries = load_queries()
    judgments = load_judgments()
    if not args.build_pool and not judgments:
        log.error("No relevance judgments are available. Metrics are not computed because unjudged jobs are not non-relevant. "
                  "Annotate jobs at /evaluation/annotate, then run --merge-pool reports/evaluation_results/pool_for_annotation.csv.")
        return 2
    pool_sizes = None
    pool_job_ids = None
    pool_path = out_dir / "pool_for_annotation.csv"
    if not args.build_pool and pool_path.is_file():
        try:
            _, pool_rows = read_pool(
                pool_path,
                query_ids={str(query["id"]) for query in queries},
                query_texts={str(query["id"]): query["text"] for query in queries},
            )
            pool_sizes = Counter(row["query_id"] for row in pool_rows)
            pool_job_ids = {}
            for row in pool_rows:
                pool_job_ids.setdefault(row["query_id"], set()).add(int(row["job_id"]))
        except (AnnotationFileError, OSError) as exc:
            log.error("Could not validate annotation-pool coverage: %s", exc)
            return 2
    if pool_sizes is not None:
        incomplete = [query_id for query_id, size in pool_sizes.items() if len(judgments.get(query_id, {})) < size]
        if incomplete:
            log.warning("Judgments are incomplete for %d queries. Precision is reported only when top-K results are judged; "
                        "recall, AP, and NDCG are unavailable until that query's pool is fully judged.", len(incomplete))
    ev = Evaluator(engine, queries, judgments, k=args.k, repository=repo,
                   pool_sizes=pool_sizes, pool_job_ids=pool_job_ids)

    if args.build_pool:
        pool_path = out_dir / "pool_for_annotation.csv"
        sources_path = out_dir / "pool_sources.csv"
        if pool_path.exists() or sources_path.exists():
            log.error("Refusing to overwrite an existing annotation pool or source map. Keep annotating %s; move it explicitly before building a different pool.",
                      pool_path)
            return 2
        sheet, sources = ev.build_pool(top_n=args.pool_depth)
        sheet.to_csv(pool_path, index=False)
        sources.to_csv(sources_path, index=False)
        log.info("Pool of %d (query, posting) pairs written to %s. Fill the 'relevance' column "
                 "(0/1/2) in the Flask annotation page or CSV and import with --merge-pool. "
                 "Do not show pool_sources.csv to the judges.", len(sheet), pool_path)
        return 0

    if args.tune:
        grid = ev.grid_search_bm25()
        grid.to_csv(out_dir / "bm25_grid_search.csv", index=False)
        log.info("BM25 grid search (dev queries), best first:\n%s", grid.to_string(index=False))

    per_query = ev.evaluate()
    per_query.to_csv(out_dir / "per_query_metrics.csv", index=False)
    for split in ("test", "dev", "all"):
        summary = ev.summarize(per_query, split)
        summary.to_csv(out_dir / f"summary_{split}.csv")
        if split == "test":
            log.info("Mean metrics @%d on the test queries:\n%s", args.k, summary.to_string())
            plot_method_comparison(summary, charts_dir / "method_comparison_test.png")
    by_cat = ev.by_category(per_query, "test")
    by_cat.to_csv(out_dir / "summary_by_category_test.csv")
    ev.wilcoxon(per_query, "test").to_csv(out_dir / "wilcoxon_test.csv", index=False)
    for metric in ("ap", "ndcg"):
        plot_category_metric(by_cat, metric, charts_dir / f"category_{metric}_test.png")
    log.info("Results written to %s and charts to %s", out_dir, charts_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
