from .metrics import precision, recall, average_precision

def evaluate(results, judgments, k=10):
	rows = {}
	for query, retrieved in results.items():
		relevant = set(judgments.get(query, set()))
		rows[query] = {"precision": precision(retrieved, relevant, k), "recall": recall(retrieved, relevant, k), "average_precision": average_precision(retrieved[:k], relevant)}
	return rows
