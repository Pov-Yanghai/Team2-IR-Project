def precision(retrieved, relevant, k=None):
	items = list(retrieved)[:k] if k else list(retrieved)
	return sum(item in relevant for item in items) / len(items) if items else 0.0

def recall(retrieved, relevant, k=None):
	items = list(retrieved)[:k] if k else list(retrieved)
	return sum(item in relevant for item in items) / len(relevant) if relevant else 0.0

def f1_score(retrieved, relevant, k=None):
	p, r = precision(retrieved, relevant, k), recall(retrieved, relevant, k)
	return 2 * p * r / (p + r) if p + r else 0.0

def average_precision(retrieved, relevant):
	relevant = set(relevant); hits = 0; score = 0.0
	for rank, item in enumerate(retrieved, 1):
		if item in relevant: hits += 1; score += hits / rank
	return score / len(relevant) if relevant else 0.0

def mean_average_precision(results, judgments):
	return sum(average_precision(results[q], judgments.get(q, set())) for q in results) / len(results) if results else 0.0
