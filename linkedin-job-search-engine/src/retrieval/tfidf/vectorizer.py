import math
from collections import Counter

class TfidfVectorizer:
	def __init__(self, index): self.index = index
	def vectorize(self, tokens):
		counts = Counter(tokens); result = {}
		for term, count in counts.items():
			df = len(self.index.get_postings(term))
			result[term] = (1 + math.log(count)) * math.log((len(self.index) + 1) / (df + 1)) + 1
		return result
