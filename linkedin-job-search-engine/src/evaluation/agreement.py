"""Helpers for reproducible, blind double annotation and agreement checks."""
import math
import random

import pandas as pd

from src.evaluation.metrics import cohens_kappa


PAIR_COLUMNS = ("query_id", "job_id")


def double_annotation_sample(pool, fraction=0.20, seed=42):
    """Return a shuffled, ungraded sample of unique query/job pairs from a pool."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")
    missing = set(PAIR_COLUMNS) - set(pool.columns)
    if missing:
        raise ValueError(f"Pool is missing columns: {', '.join(sorted(missing))}.")
    pairs = pool.drop_duplicates(list(PAIR_COLUMNS)).copy()
    if pairs.empty:
        return pairs
    count = min(len(pairs), math.ceil(len(pairs) * fraction))
    selected = pairs.sample(n=count, random_state=seed).copy()
    if "relevance" in selected:
        selected["relevance"] = ""
    return selected.reset_index(drop=True)


def agreement_report(primary, secondary):
    """Calculate nominal Cohen's kappa for completed overlapping query/job judgments."""
    required = set(PAIR_COLUMNS) | {"relevance"}
    for name, frame in (("primary", primary), ("secondary", secondary)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} judgments are missing columns: {', '.join(sorted(missing))}.")
        if frame.duplicated(list(PAIR_COLUMNS)).any():
            raise ValueError(f"{name} judgments contain duplicate query/job pairs.")
        raw_grades = frame["relevance"].fillna("").astype(str).str.strip()
        grades = pd.to_numeric(raw_grades, errors="coerce")
        populated = raw_grades.ne("")
        if (grades[populated].isna() | ~grades[populated].isin((0, 1, 2))).any():
            raise ValueError(f"{name} judgments contain grades outside 0, 1, and 2.")
    left = primary[list(required)].rename(columns={"relevance": "primary_grade"})
    right = secondary[list(required)].rename(columns={"relevance": "secondary_grade"})
    joined = left.merge(right, on=list(PAIR_COLUMNS), how="inner", validate="one_to_one")
    joined["primary_grade"] = pd.to_numeric(joined["primary_grade"], errors="coerce")
    joined["secondary_grade"] = pd.to_numeric(joined["secondary_grade"], errors="coerce")
    joined = joined.dropna(subset=["primary_grade", "secondary_grade"])
    if joined.empty:
        return {"items_compared": 0, "cohens_kappa": None}
    grades_a = joined["primary_grade"].astype(int).tolist()
    grades_b = joined["secondary_grade"].astype(int).tolist()
    return {"items_compared": len(joined), "cohens_kappa": cohens_kappa(grades_a, grades_b)}
