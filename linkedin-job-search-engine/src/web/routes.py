from flask import Blueprint, current_app, render_template, request

web = Blueprint("web", __name__)

@web.get("/")
def index(): return render_template("index.html")

@web.get("/search")
def search():
	query = request.args.get("q", "").strip(); model = request.args.get("model", "bm25")
	results = current_app.config["SEARCH_ENGINE"].search(query, model)
	jobs = [{"job_id": doc_id, "score": score} for doc_id, score in results]
	return render_template("results.html", query=query, model=model, results=jobs)
