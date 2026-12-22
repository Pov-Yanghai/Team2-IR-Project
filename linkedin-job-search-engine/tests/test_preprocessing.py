from src.preprocessing.normalizer import normalize
from src.preprocessing.tokenizer import tokenize
from src.preprocessing.skill_extractor import extract_skills

def test_preprocessing():
	assert normalize(" Python,  DATA! ") == "python data"
	assert "python" in tokenize("Python and SQL")
	assert extract_skills("Python and SQL") == ["python", "sql"]
