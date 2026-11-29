"""
routes/main_routes.py
=====================
Blueprint for main user-facing routes (index and upload).
"""

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    current_app,
)

from app import login_required
from services.upload_service import UploadService
from services.prediction_service import PredictionService

main_bp = Blueprint('main', __name__)


def get_services():
    db = current_app.extensions["db"]
    return UploadService(db), PredictionService(db, current_app.classifier)


@main_bp.route("/")
def index():
    return render_template("index.html")


@main_bp.route("/upload", methods=["POST"])
@login_required
def upload_file():
    if current_app.classifier is None:
        flash("Model deteksi belum tersedia. Silakan latih model terlebih dahulu.", "danger")
        return redirect(url_for("main.index"))

    if "file" not in request.files:
        flash("No file part", "danger")
        return redirect(url_for("main.index"))

    file = request.files["file"]
    if not file or not file.filename:
        flash("No file selected.", "danger")
        return redirect(url_for("main.index"))

    upload_svc, prediction_svc = get_services()
    success, result_msg, upload_id = upload_svc.save_file(file, session["user_id"])

    if not success:
        flash(result_msg, "danger")
        return redirect(url_for("main.index"))

    relative_filepath = result_msg
    analysis_success, pred_class, confidence = prediction_svc.analyze_image(
        upload_id, relative_filepath
    )

    if not analysis_success:
        upload_svc.delete_upload(upload_id, relative_filepath)
        flash(pred_class, "danger")
        return redirect(url_for("main.index"))

    flash(f"Analysis Complete! Result: {pred_class} ({confidence}%)", "success")
    return render_template(
        "index.html",
        uploaded_image_url=url_for(
            "static", filename=f"uploads/{relative_filepath.rsplit('/', 1)[-1]}"
        ),
        pred_class=pred_class,
        confidence=confidence,
    )
