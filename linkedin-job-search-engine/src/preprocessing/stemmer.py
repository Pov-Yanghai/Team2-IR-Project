"""Porter stemmer wrapper with caching. Technical tokens (c++, .net, 5+) are never stemmed."""
from functools import lru_cache

from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()

@lru_cache(maxsize=500_000)
def stem_token(token):
    if len(token) <= 3 or not token.isalpha():
        return token
    return _stemmer.stem(token)

def stem_tokens(tokens):
    return [stem_token(t) for t in tokens]

