"""IR metrics. ``grades`` are graded judgments (0, 1, 2) of the ranked list; unjudged = 0.
Binary measures treat a grade >= 1 as relevant."""
import math


def _relevant(grade):
    return grade >= 1


def precision_at_k(grades, k):
    return sum(_relevant(g) for g in grades[:k]) / k if k else 0.0


def recall_at_k(grades, k, total_relevant):
    if total_relevant <= 0:
        return 0.0
    return sum(_relevant(g) for g in grades[:k]) / total_relevant


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def average_precision(grades, total_relevant, k=None):
    """Sum of precision at each relevant rank divided by the number of relevant documents."""
    if total_relevant <= 0:
        return 0.0
    top = grades[:k] if k else grades
    hits, total = 0, 0.0
    for rank, grade in enumerate(top, start=1):
        if _relevant(grade):
            hits += 1
            total += hits / rank
    return total / total_relevant


def dcg_at_k(grades, k):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def ndcg_at_k(grades, k, all_grades):
    """NDCG@k; the ideal ranking is built from all judged grades of the query."""
    ideal = dcg_at_k(sorted(all_grades, reverse=True), k)
    return dcg_at_k(grades, k) / ideal if ideal > 0 else 0.0


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def cohens_kappa(labels_a, labels_b):
    """Cohen's kappa between two annotators' labels (same length)."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Label lists must be non-empty and of equal length.")
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    categories = set(labels_a) | set(labels_b)
    expected = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
