"""
routes/dashboard_routes.py
==========================
Blueprint for the admin dashboard and report routes.
"""

from flask import Blueprint, render_template
from services.report_service import ReportService
from database.db_manager import DatabaseManager
from config import BaseConfig

# We import the admin_required decorator from app.py where it's defined
# Wait, let's redefine it here or import it from auth_routes if we want to avoid circular import.
# Actually, it's better to move `admin_required` into a utils or auth_routes.
# For now, let's import it from app.py
from app import admin_required

dashboard_bp = Blueprint('dashboard', __name__)

def get_report_service():
    db = DatabaseManager(BaseConfig.DB_HOST, BaseConfig.DB_USER, BaseConfig.DB_PASS, BaseConfig.DB_NAME)
    return ReportService(db)

@dashboard_bp.route("/dashboard")
@admin_required
def dashboard():
    return render_template("dashboard.html")

@dashboard_bp.route("/reports/1_users")
@admin_required
def report_users():
    users = get_report_service().get_users()
    return render_template("reports/1_users.html", data=users)

@dashboard_bp.route("/reports/2_datasets")
@admin_required
def report_datasets():
    datasets = get_report_service().get_datasets()
    return render_template("reports/2_datasets.html", data=datasets)

@dashboard_bp.route("/reports/3_uploads")
@admin_required
def report_uploads():
    uploads = get_report_service().get_uploads()
    return render_template("reports/3_uploads.html", data=uploads)

@dashboard_bp.route("/reports/4_results")
@admin_required
def report_results():
    results = get_report_service().get_results()
    return render_template("reports/4_results.html", data=results)

@dashboard_bp.route("/reports/5_history")
@admin_required
def report_history():
    history = get_report_service().get_history()
    return render_template("reports/5_history.html", data=history)

@dashboard_bp.route("/reports/6_stats")
@admin_required
def report_stats():
    ai_count, real_count = get_report_service().get_stats()
    return render_template("reports/6_stats.html", ai_count=ai_count, real_count=real_count)

@dashboard_bp.route("/reports/7_accuracy")
@admin_required
def report_accuracy():
    metrics = get_report_service().get_accuracy()
    return render_template("reports/7_accuracy.html", data=metrics)

@dashboard_bp.route("/reports/8_recap")
@admin_required
def report_recap():
    total_analyzed, total_users, metrics = get_report_service().get_recap()
    ai_count, real_count = get_report_service().get_stats()
    
    recap_data = {
        "total_analyzed": total_analyzed,
        "ai_count": ai_count,
        "real_count": real_count,
        "total_users": total_users,
    }
    
    return render_template(
        "reports/8_recap.html",
        data=recap_data
    )
