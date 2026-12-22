import re
from .normalizer import normalize
from .stopwords import remove_stopwords
from .stemmer import stem_tokens

def tokenize(text, *, remove_stops=True, stemming=True):
	tokens = re.findall(r"[a-z0-9]+(?:[+.#/-][a-z0-9]+)*", normalize(text))
	if remove_stops:
		tokens = remove_stopwords(tokens)
	return stem_tokens(tokens) if stemming else tokens
