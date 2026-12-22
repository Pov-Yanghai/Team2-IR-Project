import json
from pathlib import Path
from .inverted_index import InvertedIndex
from .document_stats import DocumentStats

def save_index(index, stats, path):
	target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
	payload = {"postings": {k: v for k, v in index.postings.items()}, "documents": index.documents, "stats": stats.__dict__}
	target.write_text(json.dumps(payload), encoding="utf-8")

def load_index(path):
	payload = json.loads(Path(path).read_text(encoding="utf-8"))
	index = InvertedIndex(); index.documents = payload["documents"]
	index.postings.update(payload["postings"])
	return index, DocumentStats(**payload["stats"])
