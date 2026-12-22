from src.indexing.inverted_index import InvertedIndex
from src.retrieval.tfidf.cosine_similarity import TfidfRetriever

def test_tfidf():
	index = InvertedIndex(); index.add_document("1", ["python", "python"]); index.add_document("2", ["sql"])
	assert TfidfRetriever(index).search("python")[0][0] == "1"
