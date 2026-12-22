import math
from src.preprocessing.tokenizer import tokenize
from .vectorizer import TfidfVectorizer

def cosine_similarity(left, right):
	keys = set(left) | set(right)
	denominator = math.sqrt(sum(left.get(k, 0) ** 2 for k in keys) * sum(right.get(k, 0) ** 2 for k in keys))
	return sum(left.get(k, 0) * right.get(k, 0) for k in keys) / denominator if denominator else 0.0

class TfidfRetriever:
	def __init__(self, index): self.index, self.vectorizer = index, TfidfVectorizer(index)
	def search(self, query, top_k=10):
		query_vector = self.vectorizer.vectorize(tokenize(query)); results = []
		for doc_id in self.index.document_ids():
			tokens = [term for term, posting in self.index.postings.items() if doc_id in posting for _ in range(posting[doc_id])]
			score = cosine_similarity(query_vector, self.vectorizer.vectorize(tokens))
			if score: results.append((doc_id, score))
		return sorted(results, key=lambda item: (-item[1], item[0]))[:top_k]
