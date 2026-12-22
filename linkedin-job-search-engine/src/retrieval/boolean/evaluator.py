from .parser import parse

class BooleanEvaluator:
	def __init__(self, index): self.index = index

	def search(self, query):
		tokens = parse(query); position = 0; universe = self.index.document_ids()

		def peek(): return tokens[position] if position < len(tokens) else None
		def consume():
			nonlocal position
			token = peek(); position += 1; return token
		def primary():
			token = consume()
			if token == "(":
				result = expression()
				if peek() == ")": consume()
				return result
			return set(self.index.get_postings(token.lower())) if token else set()
		def unary():
			if (peek() or "").upper() == "NOT":
				consume(); return universe - unary()
			return primary()
		def conjunction():
			result = unary()
			while peek() and (peek().upper() == "AND" or peek() not in {"OR", ")"}):
				if peek().upper() == "AND": consume()
				result &= unary()
			return result
		def expression():
			result = conjunction()
			while (peek() or "").upper() == "OR": consume(); result |= conjunction()
			return result
		return expression()

def boolean_search(index, query):
	return BooleanEvaluator(index).search(query)
