"""Regex tokenizer that preserves technical tokens such as c++, c#, .net and node.js."""
import re

from src.preprocessing.normalizer import normalize_text

TOKEN_RE = re.compile(r"\.net\b|[a-z][a-z0-9]*\.js\b|[a-z0-9]+(?:[+#]{1,2})?", re.IGNORECASE)
MAX_TOKEN_LEN = 30
KEEP_SINGLE_CHAR = frozenset({"c", "r"})

def _valid(token):
    if len(token) > MAX_TOKEN_LEN:
        return False
    if len(token) == 1 and token not in KEEP_SINGLE_CHAR:
        return False
    if token.isdigit() and len(token) > 8:
        return False
    return True

def tokenize(text):
    """Normalise ``text`` and split it into lowercase tokens."""
    return [t for t in TOKEN_RE.findall(normalize_text(text)) if _valid(t)]
