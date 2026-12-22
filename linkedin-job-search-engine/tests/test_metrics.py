from src.evaluation.metrics import precision, recall, average_precision

def test_metrics():
	assert precision(["a", "x"], {"a", "b"}) == 0.5
	assert recall(["a", "x"], {"a", "b"}) == 0.5
	assert average_precision(["a", "x", "b"], {"a", "b"}) == 0.8333333333333333
