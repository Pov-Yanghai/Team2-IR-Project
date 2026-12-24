"""Flask application entry point.  Run:  python app.py   (or: flask --app app run)"""
from flask import Flask

from src.evaluation.web_routes import bp as evaluation_bp
from src.utils.config import Config
from src.web.routes import bp


def create_app(config=None):
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        SECRET_KEY=Config.SECRET_KEY,
        INDEX_DIR=str(Config.INDEX_DIR),
        DATABASE_PATH=str(Config.DATABASE_PATH),
        ANNOTATION_POOL_PATH=str(Config.REPORTS_DIR / "evaluation_results" / "pool_for_annotation.csv"),
        RESULTS_PER_PAGE=Config.RESULTS_PER_PAGE,
        SEARCH_ENGINE=None,
    )
    if config:
        app.config.update(config)
    app.register_blueprint(bp)
    app.register_blueprint(evaluation_bp)
    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
