from src.indexing.index_builder import build_index
from src.indexing.index_storage import save_index, load_index
import pandas as pd

def test_index_and_storage(tmp_path):
	index, stats = build_index(pd.DataFrame([{"job_id": "1", "title": "Python developer"}, {"job_id": "2", "title": "SQL analyst"}]))
	assert index.get_postings("python") == {"1": 1}; assert stats.document_count == 2
	path = tmp_path / "index.json"; save_index(index, stats, path); loaded, _ = load_index(path); assert loaded.document_ids() == {"1", "2"}
