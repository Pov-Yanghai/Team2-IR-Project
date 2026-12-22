import re

def parse(query):
	return re.findall(r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+", query, flags=re.I)
