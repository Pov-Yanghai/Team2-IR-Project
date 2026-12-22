"""Small rule-based stemmer suitable for this project and its tests."""
import re

def stem(token: str) -> str:
	token = token.lower()
	if len(token) > 5 and token.endswith("ies"):
		return token[:-3] + "y"
	for suffix in ("ing", "ed", "es", "s"):
		if len(token) > len(suffix) + 2 and token.endswith(suffix):
			return re.sub(r"(.)\1$", r"\1", token[:-len(suffix)])
	return token

def stem_tokens(tokens):
	return [stem(token) for token in tokens]
