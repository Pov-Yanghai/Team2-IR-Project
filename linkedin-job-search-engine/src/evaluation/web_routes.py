"""Flask routes for the human relevance annotation workflow."""
import csv
import hmac
import secrets
from pathlib import Path

from flask import Blueprint, current_app, redirect, render_template, request, session, url_for

from src.database.job_repository import JobRepository
from src.evaluation.annotation import AnnotationFileError, read_pool, update_grade
from src.evaluation.evaluator import load_queries

bp = Blueprint("evaluation", __name__, url_prefix="/evaluation")


def _pool_paths():
    pool_path = Path(current_app.config.get("ANNOTATION_POOL_PATH", "reports/evaluation_results/pool_for_annotation.csv"))
    sources_path = pool_path.with_name("pool_sources.csv")
    return pool_path, sources_path


def _allowed_pairs(sources_path):
    if not sources_path.is_file():
        return None
    with sources_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"query_id", "job_id"}.issubset(reader.fieldnames):
            raise AnnotationFileError("pool_sources.csv is missing its query_id/job_id columns.")
        try:
            return {(str(row["query_id"]).strip(), str(int(row["job_id"]))) for row in reader}
        except (TypeError, ValueError):
            raise AnnotationFileError("pool_sources.csv contains an invalid query/job pair.") from None


def _annotation_context(rows, query_rows, query, index, error=None, message=None):
    job_ids = sorted({int(row["job_id"]) for row in query_rows})
    repository = JobRepository(current_app.config["DATABASE_PATH"])
    jobs = {job["job_id"]: job for job in repository.get_jobs(job_ids)}
    completed = sum(bool(row["relevance"]) for row in rows)
    total = len(rows)
    item = query_rows[index] if query_rows else None
    job = jobs.get(int(item["job_id"])) if item else None
    query_completed = sum(bool(row["relevance"]) for row in query_rows)
    return {
        "item": item, "job": job, "query": query, "index": index, "total": total,
        "completed": completed, "query_completed": query_completed, "query_total": len(query_rows),
        "query_options": [
            {"id": qid, "text": q["text"],
             "completed": sum(bool(row["relevance"]) for row in rows if row["query_id"] == qid),
             "total": sum(row["query_id"] == qid for row in rows)}
            for q in load_queries() for qid in [str(q["id"])]
            if any(row["query_id"] == qid for row in rows)
        ],
        "error": error, "message": message, "csrf_token": session.get("annotation_csrf", ""),
    }


def _render_pool_error(message, status=400):
    return render_template("evaluation/annotation.html", error=message, total=0, completed=0), status


@bp.route("/annotate", methods=["GET", "POST"])
def annotate():
    pool_path, sources_path = _pool_paths()
    queries = load_queries()
    query_ids = {str(query["id"]) for query in queries}
    query_texts = {str(query["id"]): query["text"] for query in queries}
    repository = JobRepository(current_app.config["DATABASE_PATH"])
    try:
        raw_rows = read_pool(pool_path)
        valid_job_ids = {job["job_id"] for job in repository.get_jobs([int(row["job_id"]) for row in raw_rows[1]])}
        _, rows = read_pool(pool_path, query_ids=query_ids, valid_job_ids=valid_job_ids,
                    allowed_pairs=_allowed_pairs(sources_path), query_texts=query_texts)
    except (AnnotationFileError, OSError) as exc:
        return _render_pool_error(str(exc), 404 if not pool_path.is_file() else 400)
    if not rows:
        return _render_pool_error("The annotation pool has no job/query rows.", 400)

    query_map = {str(query["id"]): query for query in queries}
    query_id = (request.values.get("query_id") or "").strip()
    if query_id and query_id not in query_map:
        return _render_pool_error(f"Unknown evaluation query ID: {query_id}.", 400)
    if not query_id:
        query_id = next((str(query["id"]) for query in queries
                         if any(row["query_id"] == str(query["id"]) and not row["relevance"]
                                for row in rows)), str(queries[0]["id"]))
    query_rows = [row for row in rows if row["query_id"] == query_id]
    query = query_map[query_id]
    if not query_rows:
        return _render_pool_error(f"No pooled job postings are available for query {query_id}.", 404)

    if request.method == "POST":
        token = request.form.get("csrf_token", "")
        if not hmac.compare_digest(token, session.get("annotation_csrf", "")):
            return _render_pool_error("Your form expired. Reload the page and try again.", 400)
        try:
            index = int(request.form.get("index", ""))
            if not 0 <= index < len(query_rows):
                raise ValueError
        except ValueError:
            return _render_pool_error("The requested annotation item is outside the pool.", 400)
        action = request.form.get("action", "save")
        if action not in {"previous", "skip", "save", "save_next"}:
            return _render_pool_error("Unknown annotation action.", 400)
        grade = request.form.get("relevance", "").strip()
        message = None
        if grade:
            try:
                completed, total = update_grade(pool_path, query_rows[index]["query_id"],
                                                query_rows[index]["job_id"], grade)
            except (AnnotationFileError, OSError) as exc:
                context = _annotation_context(rows, query_rows, query, index, error=str(exc))
                return render_template("evaluation/annotation.html", **context), 400
            message = f"Saved grade. {completed} of {total} postings judged."
        elif action in {"save", "save_next"}:
            context = _annotation_context(rows, query_rows, query, index,
                                          error="Select a relevance grade before saving.")
            return render_template("evaluation/annotation.html", **context), 400

        if action == "previous":
            target = max(0, index - 1)
        elif action in {"skip", "save_next"}:
            target = min(len(query_rows) - 1, index + 1)
        else:
            target = index
        return redirect(url_for("evaluation.annotate", query_id=query_id, index=target,
                                saved="1" if message else None))

    session.setdefault("annotation_csrf", secrets.token_urlsafe(32))
    try:
        requested_index = request.args.get("index", type=int)
        if requested_index is None:
            index = next((i for i, row in enumerate(query_rows) if not row["relevance"]), 0)
        else:
            index = min(max(requested_index, 0), len(query_rows) - 1)
    except (TypeError, ValueError):
        index = 0
    context = _annotation_context(rows, query_rows, query, index, message=(
        "Judgment saved." if request.args.get("saved") else None))
    context["csrf_token"] = session["annotation_csrf"]
    return render_template("evaluation/annotation.html", **context)
