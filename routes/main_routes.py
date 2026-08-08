"""
routes/main_routes.py
=====================
Blueprint for main user-facing routes (index and upload).
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash, session
from services.upload_service import UploadService
from services.prediction_service import PredictionService
from database.db_manager import DatabaseManager
from config import BaseConfig

# The blueprint
main_bp = Blueprint('main', __name__)

def get_services():
    """Helper to get initialized services."""
    db = DatabaseManager(BaseConfig.DB_HOST, BaseConfig.DB_USER, BaseConfig.DB_PASS, BaseConfig.DB_NAME)
    upload_svc = UploadService(db)
    from flask import current_app
    prediction_svc = PredictionService(db, current_app.classifier)
    return upload_svc, prediction_svc

@main_bp.route("/")
def index():
    return render_template("index.html")

@main_bp.route("/upload", methods=["POST"])
def upload_file():
    user_id = session.get("user_id")
    if not user_id:
        flash("You must be logged in to upload images.", "warning")
        return redirect(url_for("auth.login"))

    if "file" not in request.files:
        flash("No file part", "danger")
        return redirect(url_for("main.index"))

    file = request.files["file"]
    
    upload_svc, prediction_svc = get_services()
    
    # 1. Validate & Save File
    success, result_msg, upload_id = upload_svc.save_file(file, user_id)
    
    if not success:
        flash(result_msg, "danger")
        return redirect(url_for("main.index"))
        
    relative_filepath = result_msg  # on success, save_file returns filepath
    
    # 2. Analyze Image
    analysis_success, pred_class, confidence = prediction_svc.analyze_image(upload_id, relative_filepath)
    
    if not analysis_success:
        flash(pred_class, "danger") # pred_class holds error msg on failure
        return redirect(url_for("main.index"))

    # 3. Render results
    flash(f"Analysis Complete! Result: {pred_class} ({confidence}%)", "success")
    return render_template(
        "index.html",
        uploaded_image=relative_filepath,
        pred_class=pred_class,
        confidence=confidence,
    )
