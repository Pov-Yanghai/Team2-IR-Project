from collections import defaultdict, Counter

class InvertedIndex:
	def __init__(self):
		self.postings = defaultdict(dict)
		self.documents = {}

	def add_document(self, doc_id, text_or_tokens):
		tokens = text_or_tokens if not isinstance(text_or_tokens, str) else text_or_tokens.split()
		tokens = list(tokens)
		self.documents[str(doc_id)] = len(tokens)
		for token, count in Counter(tokens).items():
			self.postings[str(token)][str(doc_id)] = count

	def get_postings(self, term):
		return dict(self.postings.get(str(term), {}))

	def document_ids(self):
		return set(self.documents)

	def __len__(self):
		return len(self.documents)
