"""Flask routes: search form, results page, error handlers."""
import threading

from flask import Blueprint, current_app, render_template, request

from src.database.job_repository import JobRepository
from src.retrieval.search_engine import FILTERS, METHODS, SearchEngine, SearchRequest
from src.utils.config import Config
from src.utils.helpers import highlight_snippet, paginate
from src.utils.logger import get_logger

log = get_logger(__name__)
bp = Blueprint("main", __name__)
_lock = threading.Lock()


class EngineUnavailable(RuntimeError):
    pass


def get_engine():
    """Load the search engine lazily (once) from the serialised index and the SQLite store."""
    engine = current_app.config.get("SEARCH_ENGINE")
    if engine is not None:
        return engine
    with _lock:
        engine = current_app.config.get("SEARCH_ENGINE")
        if engine is None:
            try:
                engine = SearchEngine.from_paths(current_app.config["INDEX_DIR"], current_app.config["DATABASE_PATH"])
            except Exception as exc:
                log.error("Search engine could not be loaded: %s", exc)
                raise EngineUnavailable(
                    "The search index is not available yet. Run scripts/prepare_dataset.py, "
                    "scripts/build_index.py and scripts/initialize_database.py first.") from exc
            current_app.config["SEARCH_ENGINE"] = engine
    return engine


def _form_values():
    values = {k: request.args.get(k, "").strip() for k in ("q", "title", "skills", "location", *FILTERS)}
    mode = request.args.get("mode", "")
    requested_method = request.args.get("method")
    method = requested_method or "bm25"
    if mode not in ("auto", "manual"):
        mode = "manual" if requested_method in METHODS else "auto"
    values["method"] = method if method in METHODS else "bm25"
    values["mode"] = mode
    values["sort"] = request.args.get("sort", "relevance")
    if values["sort"] not in ("relevance", "newest"):
        values["sort"] = "relevance"
    return values


def _options(engine):
    return {"methods": METHODS, **({k: engine.filter_options[k] for k in FILTERS} if engine else {k: [] for k in FILTERS})}


@bp.route("/")
def index():
    try:
        engine = get_engine()
        notice = None
    except EngineUnavailable as exc:
        engine, notice = None, str(exc)
    return render_template("index.html", form=_form_values(), options=_options(engine), notice=notice)


@bp.route("/search")
def search():
    engine = get_engine()
    form = _form_values()
    options = _options(engine)
    req = SearchRequest(query=form["q"], title=form["title"], skills=form["skills"], location=form["location"],
                        method=form["method"], mode=form["mode"], sort=form["sort"],
                        **{k: form[k] for k in FILTERS})
    result = engine.search(req)
    if not result.ranked:
        form["sort"] = "newest"
    per_page = current_app.config["RESULTS_PER_PAGE"]
    page = paginate(len(result.job_ids), request.args.get("page", 1, type=int), per_page)
    jobs = []
    if not result.error and result.total:
        ids = result.job_ids[page["start"]:page["end"]]
        rows = JobRepository(current_app.config["DATABASE_PATH"]).get_jobs(ids)
        score_by_id = dict(zip(result.job_ids[page["start"]:page["end"]], result.scores[page["start"]:page["end"]])) \
            if result.scores is not None else {}
        for row in rows:
            row["skill_list"] = [s for s in (row.get("skills") or "").split("|") if s][:8]
            row["snippet"] = highlight_snippet(row.get("description"), result.highlight_terms)
            row["score"] = score_by_id.get(row["job_id"])
            jobs.append(row)
    base_args = {k: v for k, v in request.args.items() if k != "page"}
    return render_template("results.html", form=form, options=options, result=result, jobs=jobs,
                           page=page, base_args=base_args,
                           method_label=METHODS[result.method] if result.method in METHODS else result.method)


@bp.app_errorhandler(EngineUnavailable)
def engine_unavailable(exc):
    return render_template("error.html", code=503, title="Search index not ready", message=str(exc)), 503


@bp.app_errorhandler(404)
def not_found(_exc):
    return render_template("error.html", code=404, title="Page not found",
                           message="The page you requested does not exist."), 404


@bp.app_errorhandler(500)
def server_error(_exc):
    return render_template("error.html", code=500, title="Something went wrong",
                           message="An unexpected error occurred while processing your request."), 500
