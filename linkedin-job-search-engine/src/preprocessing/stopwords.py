STOPWORDS = frozenset("a an and are as at be by for from has have in is it of on or that the to with this was were will you your".split())

def remove_stopwords(tokens):
	return [token for token in tokens if token not in STOPWORDS]
