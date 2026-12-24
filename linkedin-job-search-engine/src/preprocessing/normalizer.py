"""Text normalisation: Unicode (NFKC), accent folding, lowercase, whitespace."""
import re
import unicodedata

_WS = re.compile(r"\s+")
_DASHES = {ord(c): "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"}
_QUOTES = {ord("\u2018"): "'", ord("\u2019"): "'", ord("\u201c"): '"', ord("\u201d"): '"'}

def normalize_text(text, fold_accents=True):
    """Return a lowercase, NFKC-normalised, whitespace-collapsed version of ``text``."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(_DASHES).translate(_QUOTES)
    if fold_accents:
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return _WS.sub(" ", text.lower()).strip()

