import math
from src.preprocessing.tokenizer import tokenize

class BM25:
	def __init__(self, index, k1=1.5, b=0.75):
		self.index, self.k1, self.b = index, k1, b
		self.average_length = sum(index.documents.values()) / len(index) if len(index) else 0
	def search(self, query, top_k=10):
		scores = {}
		for term in tokenize(query):
			posting = self.index.get_postings(term); df = len(posting)
			idf = math.log(1 + (len(self.index) - df + 0.5) / (df + 0.5))
			for doc_id, frequency in posting.items():
				length = self.index.documents[doc_id]
				norm = 1 - self.b + self.b * length / self.average_length if self.average_length else 1
				scores[doc_id] = scores.get(doc_id, 0) + idf * frequency * (self.k1 + 1) / (frequency + self.k1 * norm)
		return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

BM25Ranker = BM25
