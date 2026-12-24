"""Run the retrieval methods on the query set and compute per-query / aggregated metrics."""
import itertools
import csv
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.evaluation import metrics as M
from src.evaluation.annotation import AnnotationFileError, parse_grade, read_pool
from src.database.job_repository import JobRepository
from src.retrieval.search_engine import SearchRequest
from src.utils.config import Config

METHODS = ("boolean_strict", "boolean_relaxed", "tfidf", "bm25")
METRIC_COLUMNS = ("precision", "recall", "f1", "ap", "ndcg")
JUDGMENT_COLUMNS = ("query_id", "job_id", "relevance")


@dataclass
class MergeSummary:
    total: int
    imported: int
    updated: int
    skipped_unjudged: int


def load_queries(path=None):
    return json.loads(Path(path or Config.QUERIES_FILE).read_text(encoding="utf-8"))


def load_judgments(path=None):
    """Return {query_id: {job_id: grade}}."""
    path = Path(path or Config.JUDGMENTS_FILE)
    if not path.is_file():
        return {}
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not set(JUDGMENT_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"Judgment file must contain columns: {', '.join(JUDGMENT_COLUMNS)}.")
        seen_pairs = set()
        for line_number, row in enumerate(reader, start=2):
            grade = parse_grade(row.get("relevance"), line_number)
            if grade is None:
                continue
            query_id = (row.get("query_id") or "").strip()
            try:
                job_id = int((row.get("job_id") or "").strip())
            except ValueError:
                raise ValueError(f"job_id on row {line_number} must be an integer.") from None
            if not query_id or job_id < 0:
                raise ValueError(f"Invalid query/job ID on judgment row {line_number}.")
            pair = (query_id, job_id)
            if pair in seen_pairs:
                raise ValueError(f"Duplicate judgment for query/job pair {query_id}/{job_id} on row {line_number}.")
            seen_pairs.add(pair)
            pair_grades = out.setdefault(query_id, {})
            pair_grades[job_id] = grade
    return out


class Evaluator:
    def __init__(self, engine, queries, judgments, k=10, repository=None, pool_sizes=None, pool_job_ids=None):
        self.engine, self.queries, self.judgments, self.k = engine, queries, judgments, k
        self.repository = repository
        self.pool_sizes = pool_sizes
        self.pool_job_ids = pool_job_ids or {}

    # ---- running a method ------------------------------------------------------------------
    def retrieve(self, query, method):
        """Return the full ordered list of job_ids a method produces for a query."""
        text, expr = query["text"], query.get("boolean")
        if method == "boolean_strict":
            result = self.engine.search_text(expr or text, method="boolean")
        elif method == "boolean_relaxed":
            result = self.engine.search_text(expr, method="boolean") if expr else \
                self.engine.search_text(text, method="boolean_relaxed")
        elif method in ("tfidf", "bm25"):
            result = self.engine.search_text(text, method=method)
        else:
            raise ValueError(f"Unknown method: {method}")
        return [int(j) for j in result.job_ids]

    def evaluate_query(self, query, method):
        qid = str(query["id"])
        judged = self.judgments.get(qid, {})
        retrieved = self.retrieve(query, method)
        pool_ids = self.pool_job_ids.get(qid)
        if pool_ids is not None:
            pool_ids = set(pool_ids)
            pool_judged = {job_id: grade for job_id, grade in judged.items() if job_id in pool_ids}
            pool_size = len(pool_ids)
            complete = pool_size > 0 and pool_ids.issubset(pool_judged)
            coverage = len(pool_judged) / pool_size if pool_size else 0.0
            all_grades = [pool_judged[job_id] for job_id in sorted(pool_judged)]
        else:
            pool_judged = dict(judged)
            pool_size = self.pool_sizes.get(qid) if self.pool_sizes is not None else len(judged)
            pool_size = max(pool_size or 0, len(judged))
            complete = bool(judged) and len(judged) >= pool_size
            coverage = len(judged) / pool_size if pool_size else 0.0
            all_grades = list(judged.values())
        top_ids = retrieved[:self.k]
        top_complete = all(job_id in pool_judged for job_id in top_ids)
        grades = [pool_judged[job_id] for job_id in top_ids if job_id in pool_judged]
        total_rel = sum(grade >= 1 for grade in all_grades) if complete else np.nan
        p = M.precision_at_k(grades, self.k) if top_complete and pool_judged else np.nan
        r = M.recall_at_k(grades, self.k, total_rel) if complete and total_rel else (0.0 if complete else np.nan)
        ap = M.average_precision(grades, total_rel, self.k) if complete else np.nan
        ndcg = M.ndcg_at_k(grades, self.k, all_grades) if complete else np.nan
        status = "unjudged" if not pool_judged else ("complete" if complete else "partial")
        row = {"query_id": qid, "category": query.get("category", ""), "split": query.get("split", ""),
               "method": method, "precision": p, "recall": r,
               "f1": M.f1(p, r) if not np.isnan(p) and not np.isnan(r) else np.nan,
               "ap": ap, "ndcg": ndcg,
               "n_returned": len(retrieved), "n_relevant_in_pool": total_rel if complete else np.nan,
               "no_results": len(retrieved) == 0,
               "judgment_status": status, "n_judged_in_pool": len(pool_judged), "n_pool_items": pool_size,
               "judgment_coverage": coverage, "n_unjudged_in_top_k": sum(job_id not in pool_judged for job_id in top_ids)}
        if method.startswith("boolean"):
            full_complete = complete and all(job_id in pool_judged for job_id in retrieved)
            if full_complete:
                full = [pool_judged[job_id] for job_id in retrieved]
                hits = sum(grade >= 1 for grade in full)
                ps = hits / len(full) if full else 0.0
                rs = hits / total_rel if total_rel else 0.0
                row.update(precision_set=ps, recall_set=rs, f1_set=M.f1(ps, rs))
            else:
                row.update(precision_set=np.nan, recall_set=np.nan, f1_set=np.nan)
        return row

    def evaluate(self, methods=METHODS, split=None):
        rows = [self.evaluate_query(q, m) for q in self.queries
                if split in (None, "all") or q.get("split") == split for m in methods]
        return pd.DataFrame(rows)

    # ---- aggregation -----------------------------------------------------------------------
    @staticmethod
    def summarize(per_query, split=None):
        df = per_query if split in (None, "all") else per_query[per_query["split"] == split]
        agg = df.groupby("method")[list(METRIC_COLUMNS)].mean()
        agg["queries"] = df.groupby("method")["query_id"].nunique()
        agg["queries_with_judgments"] = df[df["judgment_status"] != "unjudged"].groupby("method")["query_id"].nunique()
        agg["queries_complete"] = df[df["judgment_status"] == "complete"].groupby("method")["query_id"].nunique()
        agg["queries_without_judgments"] = df[df["judgment_status"] == "unjudged"].groupby("method")["query_id"].nunique()
        for column in ("queries_with_judgments", "queries_complete", "queries_without_judgments"):
            agg[column] = agg[column].fillna(0).astype(int)
        agg["mean_judgment_coverage"] = df.groupby("method")["judgment_coverage"].mean()
        agg["no_results"] = df.groupby("method")["no_results"].sum()
        return agg.reindex([m for m in METHODS if m in agg.index]).round(4)

    @staticmethod
    def by_category(per_query, split="test"):
        df = per_query[per_query["split"] == split] if split not in (None, "all") else per_query
        return df.groupby(["category", "method"])[list(METRIC_COLUMNS)].mean().round(4)

    @staticmethod
    def wilcoxon(per_query, split="test", pairs=(("bm25", "tfidf"), ("bm25", "boolean_strict"), ("tfidf", "boolean_strict"))):
        df = per_query[per_query["split"] == split] if split not in (None, "all") else per_query
        rows = []
        for metric in ("ap", "ndcg"):
            wide = df.pivot(index="query_id", columns="method", values=metric)
            for a, b in pairs:
                if a not in wide or b not in wide:
                    continue
                diff = wide[a] - wide[b]
                try:
                    valid = wide[[a, b]].dropna()
                    stat, p = scipy_stats.wilcoxon(valid[a], valid[b]) if len(valid) >= 2 and (valid[a] != valid[b]).any() else (np.nan, np.nan)
                except ValueError:
                    stat, p = np.nan, np.nan
                rows.append({"metric": metric, "method_a": a, "method_b": b,
                             "mean_diff": (valid[a] - valid[b]).mean() if len(valid) else np.nan,
                             "statistic": stat, "p_value": p, "n_queries": len(valid)})
        return pd.DataFrame(rows).round(4)

    # ---- parameter tuning (development queries only) -------------------------------------
    def grid_search_bm25(self, k1_values=(0.9, 1.2, 1.5, 2.0), b_values=(0.5, 0.75, 0.9)):
        original = (self.engine.bm25.k1, self.engine.bm25.b)
        rows = []
        try:
            for k1, b in itertools.product(k1_values, b_values):
                self.engine.bm25.k1, self.engine.bm25.b = k1, b
                res = self.evaluate(methods=("bm25",), split="dev")
                rows.append({"k1": k1, "b": b, "map": res["ap"].mean(), "ndcg": res["ndcg"].mean(),
                             "precision": res["precision"].mean()})
        finally:
            self.engine.bm25.k1, self.engine.bm25.b = original
        return pd.DataFrame(rows).sort_values("ndcg", ascending=False).round(4)

    # ---- pooling for manual relevance judgments -------------------------------------------
    def build_pool(self, top_n=15, methods=METHODS, seed=None):
        """Merge the top-N of each method per query. Returns (annotation_sheet, pool_sources).

        The annotation sheet does not reveal which method retrieved a document (blind judging).
        """
        rng = random.Random(Config.RANDOM_SEED if seed is None else seed)
        sources, order = {}, []
        for q in self.queries:
            for method in methods:
                for job_id in self.retrieve(q, method)[:top_n]:
                    key = (str(q["id"]), job_id)
                    if key not in sources:
                        order.append(key)
                    sources.setdefault(key, set()).add(method)
        rng.shuffle(order)
        jobs = {}
        if self.repository is not None:
            jobs = {j["job_id"]: j for j in self.repository.get_jobs(sorted({j for _, j in order}))}
        text_by_id = {str(q["id"]): q["text"] for q in self.queries}
        sheet = []
        for qid, job_id in order:
            job = jobs.get(job_id, {})
            sheet.append({"query_id": qid, "query_text": text_by_id[qid], "job_id": job_id,
                          "title": job.get("title", ""), "company_name": job.get("company_name", ""),
                          "location": job.get("location", ""), "employment_type": job.get("employment_type", ""),
                          "description_excerpt": (job.get("description") or "")[:600], "relevance": ""})
        src = [{"query_id": q, "job_id": j, "methods": "|".join(sorted(m))} for (q, j), m in sorted(sources.items())]
        return pd.DataFrame(sheet), pd.DataFrame(src)


def _read_allowed_pairs(path):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"query_id", "job_id"}.issubset(reader.fieldnames):
            raise AnnotationFileError(f"Pool source file {path} is missing query_id/job_id columns.")
        pairs = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                pairs.add(((row.get("query_id") or "").strip(), int(row.get("job_id", ""))))
            except ValueError:
                raise AnnotationFileError(f"Invalid query/job pair in {path} on row {line_number}.") from None
    return pairs


def _read_existing_judgments(path, query_ids, valid_job_ids):
    existing = {}
    if not path.is_file() or path.stat().st_size == 0:
        return existing
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not set(JUDGMENT_COLUMNS).issubset(reader.fieldnames):
            raise AnnotationFileError(f"Existing judgment file must contain columns: {', '.join(JUDGMENT_COLUMNS)}.")
        for line_number, row in enumerate(reader, start=2):
            query_id = (row.get("query_id") or "").strip()
            try:
                job_id = int((row.get("job_id") or "").strip())
            except ValueError:
                raise AnnotationFileError(f"Existing job_id on row {line_number} is not an integer.") from None
            grade = parse_grade(row.get("relevance"), line_number)
            if grade is None:
                continue
            if query_id not in query_ids:
                raise AnnotationFileError(f"Existing judgment has unknown query_id {query_id!r} on row {line_number}.")
            if job_id not in valid_job_ids:
                raise AnnotationFileError(f"Existing judgment job_id {job_id} is absent from the jobs database.")
            pair = (query_id, job_id)
            if pair in existing:
                raise AnnotationFileError(f"Duplicate judgment for query/job pair {query_id}/{job_id} on row {line_number}.")
            existing[pair] = grade
    return existing


def _write_judgments(path, judgments):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f"{path.name}.", suffix=".tmp", delete=False) as target:
            temporary_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=JUDGMENT_COLUMNS)
            writer.writeheader()
            for (query_id, job_id), grade in sorted(judgments.items()):
                writer.writerow({"query_id": query_id, "job_id": job_id, "relevance": grade})
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def merge_judgments(pool_csv, judgments_csv=None, db_path=None):
    """Validate and merge annotated pool rows; blank relevance cells are reported, not stored."""
    pool_path = Path(pool_csv)
    judgments_path = Path(judgments_csv or Config.JUDGMENTS_FILE)
    queries = load_queries()
    query_ids = {str(query["id"]) for query in queries}
    raw_headers, raw_rows = read_pool(pool_path)
    repository = JobRepository(db_path)
    valid_job_ids = repository.get_all_job_ids()
    allowed_pairs = _read_allowed_pairs(pool_path.with_name("pool_sources.csv"))
    query_texts = {str(query["id"]): query["text"] for query in queries}
    _, rows = read_pool(pool_path, query_ids=query_ids, valid_job_ids=valid_job_ids,
                        allowed_pairs=allowed_pairs, query_texts=query_texts)
    existing = _read_existing_judgments(judgments_path, query_ids, valid_job_ids)

    incoming = {}
    skipped_unjudged = 0
    for row in rows:
        grade = parse_grade(row.get("relevance"))
        if grade is None:
            skipped_unjudged += 1
            continue
        pair = (row["query_id"], int(row["job_id"]))
        if allowed_pairs is not None and pair not in allowed_pairs:
            raise AnnotationFileError(f"Query/job pair {pair[0]}/{pair[1]} is not in pool_sources.csv.")
        incoming[pair] = grade

    if not incoming:
        return MergeSummary(total=len(existing), imported=0, updated=0, skipped_unjudged=skipped_unjudged)

    updated = sum(pair in existing for pair in incoming)
    imported = sum(pair not in existing for pair in incoming)
    merged = dict(existing)
    merged.update(incoming)
    _write_judgments(judgments_path, merged)
    return MergeSummary(total=len(merged), imported=imported, updated=updated,
                        skipped_unjudged=skipped_unjudged)
