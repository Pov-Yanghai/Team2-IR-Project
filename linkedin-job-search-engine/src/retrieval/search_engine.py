"""Unified search entry point: query analysis, model dispatch, filters and ordering."""
import time
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.indexing.index_storage import load_index
from src.preprocessing import (ENTITY_FIELDS, query_skill_phrases, query_tokens, stem_token)
from src.retrieval import QueryTerm
from src.retrieval.bm25.ranker import BM25Ranker
from src.retrieval.boolean.evaluator import evaluate, positive_words
from src.retrieval.boolean.parser import (BooleanSyntaxError, build_relaxed, combine_and,
                                          parse_boolean)
from src.retrieval.tfidf.cosine_similarity import TfidfRanker
from src.utils.config import Config

METHODS = {"bm25": "BM25", "tfidf": "TF-IDF (cosine)",
           "boolean": "Boolean Strict (AND / OR / NOT)", "boolean_relaxed": "Boolean Relaxed (OR terms)"}
AUTO_METHOD = "auto"
FILTERS = ("employment_type", "work_arrangement", "experience_level")


@dataclass
class SearchRequest:
    query: str = ""
    title: str = ""
    skills: str = ""
    location: str = ""
    method: str = "bm25"
    mode: str = "manual"
    sort: str = "relevance"
    employment_type: str = ""
    work_arrangement: str = ""
    experience_level: str = ""

    def boxes(self):
        """(text, field) pairs; field None means 'search all fields'."""
        return [(self.query, None), (self.title, "title"), (self.skills, "skills"), (self.location, "location")]

    @property
    def has_text(self):
        return any(text.strip() for text, _ in self.boxes())


@dataclass
class SearchResult:
    method: str
    automatic: bool = False
    selection_reason: str = ""
    job_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    scores: np.ndarray = None
    total: int = 0
    ranked: bool = True
    highlight_terms: set = field(default_factory=set)
    elapsed_ms: float = 0.0
    error: str = None


class SearchEngine:
    def __init__(self, index, filter_attributes=None, bm25_k1=None, bm25_b=None, phrase_matcher=None):
        self.index = index
        self.bm25 = BM25Ranker(index, bm25_k1, bm25_b)
        self.tfidf = TfidfRanker(index)
        self.phrase_matcher = phrase_matcher
        self._filters = {}
        self.filter_options = {name: [] for name in FILTERS}
        if filter_attributes is not None:
            self.set_filter_attributes(filter_attributes)

    @classmethod
    def from_paths(cls, index_dir=None, db_path=None):
        from src.database.job_repository import JobRepository
        index = load_index(index_dir or Config.INDEX_DIR)
        repository = JobRepository(db_path)
        attrs = repository.get_filter_attributes()
        doc_positions = {int(job_id): pos for pos, job_id in enumerate(index.doc_ids)}

        def phrase_matcher(phrase, field):
            job_ids = repository.find_phrase_job_ids(phrase, field)
            return np.asarray([doc_positions[job_id] for job_id in job_ids if job_id in doc_positions], dtype=np.int32)

        return cls(index, attrs, phrase_matcher=phrase_matcher)

    @staticmethod
    def select_automatic_method(request):
        query = " ".join(text for text, _ in request.boxes() if text.strip())
        unquoted = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\'', " ", query)
        if re.search(r"(?<!\w)(?:AND|OR|NOT)(?!\w)", unquoted, re.IGNORECASE):
            return "boolean", "Boolean operators were found in your query."
        if re.search(r'"[^"\\]+"|\'[^\'\\]+\'', query):
            return "boolean", "Quoted text requests an exact phrase match."
        chunks = [part.strip() for part in request.query.replace(";", ",").split(",") if part.strip()]
        if len(chunks) >= 2 and all(query_tokens(part) for part in chunks):
            return "tfidf", "A comma-separated keyword list is best treated as a similarity search."
        return "bm25", "BM25 is the default for general job searches and natural-language queries."

    # ---- filters ---------------------------------------------------------------------------
    def set_filter_attributes(self, attrs):
        aligned = attrs.reindex(self.index.doc_ids)
        for name in FILTERS:
            if name in aligned:
                values = aligned[name].fillna("").astype(str).to_numpy()
                self._filters[name] = values
                counts = pd.Series(values[values != ""]).value_counts()
                self.filter_options[name] = list(counts.index)

    def _mask(self, request):
        mask = None
        for name in FILTERS:
            wanted = getattr(request, name)
            if wanted and name in self._filters:
                current = self._filters[name] == wanted
                mask = current if mask is None else mask & current
        return mask

    # ---- query construction ----------------------------------------------------------------
    @staticmethod
    def build_query_terms(request):
        """Analyse every input box into QueryTerms (stemmed for text fields, raw for company/location)."""
        terms = []
        for text, fld in request.boxes():
            if not text.strip():
                continue
            for raw in query_tokens(text):
                stem = stem_token(raw)
                if fld is None:
                    terms.append(QueryTerm(stem))
                elif fld in ENTITY_FIELDS:
                    terms.append(QueryTerm(raw, (fld,)))
                    if raw != stem:
                        terms.append(QueryTerm(stem, (fld,)))
                else:
                    terms.append(QueryTerm(stem, (fld,)))
            if fld in (None, "skills"):
                terms.extend(QueryTerm(p, ("skills",)) for p in query_skill_phrases(text))
        return terms

    @staticmethod
    def _highlight_terms(texts):
        words = set()
        for text in texts:
            for raw in query_tokens(text):
                words.add(raw)
                words.add(stem_token(raw))
        return words

    def build_boolean_ast(self, request, relaxed=False):
        nodes = []
        for text, fld in request.boxes():
            if not text.strip():
                continue
            nodes.append(build_relaxed(text, fld) if relaxed else parse_boolean(text, fld))
        return combine_and(nodes)

    # ---- search ----------------------------------------------------------------------------
    def search(self, request):
        """Run a search. Never raises for user errors: problems are reported in ``SearchResult.error``."""
        start = time.perf_counter()
        automatic = request.mode == AUTO_METHOD
        if automatic:
            method, reason = self.select_automatic_method(request)
        else:
            method = request.method if request.method in METHODS else "bm25"
            reason = "You selected this retrieval method manually."
        result = SearchResult(method=method, automatic=automatic, selection_reason=reason)
        if not request.has_text:
            result.error = "Please enter at least one search term."
            return result
        mask = self._mask(request)
        dates = self.index.stats.dates
        try:
            if method in ("boolean", "boolean_relaxed"):
                ast = self.build_boolean_ast(request, relaxed=(method == "boolean_relaxed"))
                docs = evaluate(ast, self.index, self.phrase_matcher)
                if mask is not None:
                    docs = docs[mask[docs]]
                docs = docs[np.argsort(-dates[docs], kind="stable")]  # unranked: most recent first
                scores, ranked = None, False
                words = [w for w in positive_words(ast)]
                result.highlight_terms = self._highlight_terms(words)
            else:
                terms = self.build_query_terms(request)
                ranker = self.bm25 if method == "bm25" else self.tfidf
                docs, raw_scores = ranker.score(terms)
                if mask is not None:
                    keep = mask[docs]
                    docs, raw_scores = docs[keep], raw_scores[keep]
                if request.sort == "newest":
                    order = np.argsort(-dates[docs], kind="stable")
                else:
                    order = np.lexsort((-dates[docs], -raw_scores))  # score desc, then newest first
                docs, scores, ranked = docs[order], raw_scores[order], True
                result.highlight_terms = self._highlight_terms([t for t, _ in request.boxes()])
        except BooleanSyntaxError as exc:
            result.error = str(exc)
            return result
        result.total = len(docs)
        limit = Config.MAX_RESULTS if ranked else None
        docs = docs[:limit] if limit else docs
        result.job_ids = self.index.doc_ids[docs]
        result.scores = None if scores is None else scores[:len(docs)]
        result.ranked = ranked
        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result

    def search_text(self, text, method="bm25", **filters):
        """Convenience wrapper for evaluation: a single free-text query box."""
        return self.search(SearchRequest(query=text, method=method, **filters))
