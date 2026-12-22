from src.indexing.inverted_index import InvertedIndex
from src.retrieval.bm25.ranker import BM25

def test_bm25():
	index = InvertedIndex(); index.add_document("1", ["python", "python"]); index.add_document("2", ["sql"])
	assert BM25(index).search("python")[0][0] == "1"
