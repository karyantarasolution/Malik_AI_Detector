"""
app.py
======
Main application entry point using the Application Factory Pattern.
"""

import os
from flask import Flask, flash, redirect, url_for, session
from functools import wraps

from config import BaseConfig
from models.cnn_classifier import CNNClassifier

# Model initialization will be attached to the app instance
def create_app():
    
    app = Flask(__name__)
    app.config.from_object(BaseConfig)

    # Database Initialization (if not exists)
    if not os.path.exists(BaseConfig.DB_PATH):
        from database.db_init import init_db
        init_db()

    # Model Initialization
    try:
        classifier = CNNClassifier(
            model_path=BaseConfig.MODEL_PATH,
            class_names=BaseConfig.CLASS_NAMES,
            image_size=BaseConfig.IMAGE_SIZE
        )
        classifier.load_model()
        app.classifier = classifier
        print("Successfully loaded CNN model.")
    except Exception as e:
        print(f"Warning: Failed to load CNN model: {e}")
        app.classifier = None

    # Register Blueprints
    from routes.auth_routes import auth_bp
    from routes.main_routes import main_bp
    from routes.dashboard_routes import dashboard_bp
    
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(dashboard_bp)

    return app

# Session Guard Decorators (Defined globally for use in Blueprints)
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
        if "user_id" not in session or session.get("role") != "admin":
            flash("Admin access required.", "danger")
            # If main.index is defined, redirect there. Otherwise, /
            return redirect(url_for("main.index"))
        return f(*args, **kwargs)
    return decorated_function

if __name__ == "__main__":
    app = create_app()
    app.run(debug=False, use_reloader=False)
