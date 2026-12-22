from src.indexing.inverted_index import InvertedIndex
from src.retrieval.boolean.evaluator import BooleanEvaluator

def test_boolean():
	index = InvertedIndex(); index.add_document("1", ["python", "sql"]); index.add_document("2", ["python"])
	assert BooleanEvaluator(index).search("python AND sql") == {"1"}
	assert BooleanEvaluator(index).search("python OR sql") == {"1", "2"}
	assert BooleanEvaluator(index).search("python AND NOT sql") == {"2"}
