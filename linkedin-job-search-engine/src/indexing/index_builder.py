from .inverted_index import InvertedIndex
from .document_stats import DocumentStats
from src.preprocessing.tokenizer import tokenize

def _value(row, field):
	try:
		value = row[field]
	except (KeyError, TypeError):
		value = ""
	return "" if value is None else str(value)

def build_index(documents, text_fields=None, id_field="job_id"):
	index = InvertedIndex()
	text_fields = text_fields or ["title", "description", "skills_desc", "location", "company_name"]
	for position, row in (documents.iterrows() if hasattr(documents, "iterrows") else enumerate(documents)):
		doc_id = _value(row, id_field) or str(position)
		text = " ".join(_value(row, field) for field in text_fields)
		index.add_document(doc_id, tokenize(text))
	return index, DocumentStats.from_index(index)
