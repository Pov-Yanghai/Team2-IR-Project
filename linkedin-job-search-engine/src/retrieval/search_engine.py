from .boolean.evaluator import BooleanEvaluator
from .tfidf.cosine_similarity import TfidfRetriever
from .bm25.ranker import BM25

class SearchEngine:
	def __init__(self, index, documents=None):
		self.index, self.documents = index, documents
		self.retrievers = {"boolean": BooleanEvaluator(index), "tfidf": TfidfRetriever(index), "bm25": BM25(index)}
	def search(self, query, model="bm25", top_k=10):
		result = self.retrievers[model.lower()].search(query)
		if isinstance(result, set): result = [(doc_id, 1.0) for doc_id in sorted(result)]
		return result[:top_k]

def search(index, query, model="bm25", top_k=10):
	return SearchEngine(index).search(query, model, top_k)
