from flask import Flask
from pathlib import Path
import pandas as pd
from src.indexing.index_builder import build_index
from src.indexing.index_storage import load_index
from src.web.routes import web

def create_app(documents=None):
	app = Flask(__name__)
	index_path = Path("data/indexes/index.json")
	if documents is None:
		if index_path.exists():
			documents = pd.DataFrame(columns=["job_id", "title", "description"])
			index, _ = load_index(index_path)
		else:
			path = Path("data/processed/jobs.csv")
			documents = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["job_id", "title", "description"])
			index, _ = build_index(documents)
	else:
		index, _ = build_index(documents)
	from src.retrieval.search_engine import SearchEngine
	app.config["SEARCH_ENGINE"] = SearchEngine(index, documents)
	app.register_blueprint(web)
	return app

app = create_app()

if __name__ == "__main__": app.run(debug=True)
