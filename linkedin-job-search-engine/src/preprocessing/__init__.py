"""Preprocessing shared by indexing (documents) and search (queries)."""
from src.preprocessing.normalizer import normalize_text
from src.preprocessing.skill_extractor import extract_skills, skill_phrase_token
from src.preprocessing.stemmer import stem_token, stem_tokens
from src.preprocessing.stopwords import STOPWORDS, remove_stopwords
from src.preprocessing.tokenizer import tokenize

FIELDS = ("title", "skills", "company", "location", "description")
STEMMED_FIELDS = frozenset({"title", "skills", "description"})
ENTITY_FIELDS = ("company", "location")  # tokenised without stemming
SKILL_SEPARATOR = "|"

def analyze_text(text, stem=True, stopwords=True):
    """Tokenise, optionally remove stop words and stem."""
    tokens = tokenize(text)
    if stopwords:
        tokens = remove_stopwords(tokens)
    return stem_tokens(tokens) if stem else tokens

def analyze_skills(value):
    """Skills are '|'-separated. Multi-word skills yield a phrase token plus their stemmed words."""
    out = []
    for skill in str(value or "").split(SKILL_SEPARATOR):
        tokens = tokenize(skill)
        if not tokens:
            continue
        if len(tokens) > 1:
            out.append("_".join(tokens))
        out.extend(stem_tokens(remove_stopwords(tokens)))
    return out

def analyze_field(field, value):
    """Field-specific analysis used identically at indexing time."""
    if field == "skills":
        return analyze_skills(value)
    if field in ENTITY_FIELDS:
        # Keep literal entity tokens for exact company/location searches, and
        # also index their stemmed forms so free-text queries use the same
        # normalization and collection statistics across every field.
        tokens = tokenize(value)
        return tokens + [stem for token in tokens if (stem := stem_token(token)) != token]
    return analyze_text(value, stem=True, stopwords=True)

def query_tokens(text):
    """Raw (unstemmed) content tokens of a query: tokenised, stop words removed."""
    return remove_stopwords(tokenize(text))

def query_skill_phrases(text):
    """Phrase tokens for lexicon skills found in a query (e.g. 'project_management')."""
    return [p for p in (skill_phrase_token(n) for n in extract_skills(text)) if p]

