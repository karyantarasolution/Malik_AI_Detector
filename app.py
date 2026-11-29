"""
app.py
======
Main application entry point using the Application Factory Pattern.
"""

import os
from datetime import datetime
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
    current_app,
)
from functools import wraps
from flask_wtf.csrf import CSRFProtect, CSRFError

from config import get_config
from models.cnn_classifier import CNNClassifier

csrf = CSRFProtect()


def create_app(config_name=None):
    app = Flask(__name__)
    app.config.from_object(
        get_config(config_name or os.environ.get("FLASK_ENV", "development"))
    )

    if not app.config.get("SECRET_KEY"):
        raise RuntimeError("SECRET_KEY must be set in the environment or .env")

    csrf.init_app(app)

    @app.context_processor
    def inject_current_year():
        return {"current_year": datetime.now().year}

    if app.config.get("DB_INIT_ON_START", True):
        from database.db_init import init_db

        init_db(app.config)

    from database.db_manager import DatabaseManager

    app.extensions["db"] = DatabaseManager(
        app.config["DB_HOST"],
        app.config["DB_USER"],
        app.config["DB_PASS"],
        app.config["DB_NAME"],
    )

    try:
        classifier = CNNClassifier(
            model_path=app.config["MODEL_PATH"],
            class_names=app.config["CLASS_NAMES"],
            image_size=app.config["IMAGE_SIZE"],
        )
        classifier.load_model()
        app.classifier = classifier
        app.logger.info("Successfully loaded CNN model.")
    except Exception as exc:
        app.logger.warning("Failed to load CNN model: %s", exc)
        app.classifier = None

    from routes.auth_routes import auth_bp
    from routes.main_routes import main_bp
    from routes.dashboard_routes import dashboard_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(dashboard_bp)

    @app.errorhandler(CSRFError)
    def handle_csrf_error(error):
        app.logger.warning("CSRF rejected: %s", error.description)
        flash("Form expired. Please try again.", "danger")
        return redirect(request.referrer or url_for("main.index"))

    @app.errorhandler(413)
    def handle_file_too_large(error):
        flash("File terlalu besar. Maksimal 16 MB.", "danger")
        return redirect(url_for("main.index"))

    @app.errorhandler(500)
    def handle_internal_error(error):
        app.logger.exception("Unhandled error: %s", error)
        return render_template("error.html"), 500

    return app


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to access this page.", "warning")
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)

    return decorated_function


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to access this page.", "warning")
            return redirect(url_for("auth.login"))

        from services.auth_service import AuthService

        db = current_app.extensions.get("db")
        user = AuthService(db).get_user_by_id(session["user_id"]) if db else None
        if not user or user.get("role") != "admin":
            session.clear()
            flash("Admin access required.", "danger")
            return redirect(url_for("main.index"))
        return f(*args, **kwargs)

    return decorated_function


if __name__ == "__main__":
    app = create_app()
    app.run(debug=False, use_reloader=False)
