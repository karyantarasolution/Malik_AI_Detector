"""
routes/auth_routes.py
=====================
Flask Blueprint for authentication routes (/login, /register, /logout).
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash, session, current_app
from services.auth_service import AuthService
from database.db_manager import DatabaseManager
from config import BaseConfig

auth_bp = Blueprint('auth', __name__)

def get_auth_service():
    """Helper to instantiate AuthService with the current DB configuration."""
    db_manager = DatabaseManager(BaseConfig.DB_HOST, BaseConfig.DB_USER, BaseConfig.DB_PASS, BaseConfig.DB_NAME)
    return AuthService(db_manager)

@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    # If user is already logged in, redirect to dashboard or home
    if "user_id" in session:
        return redirect(url_for("main.index"))

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if not username or not password:
            flash("Username and password are required.", "danger")
            return render_template("login.html")
            
        auth_service = get_auth_service()
        user = auth_service.login(username, password)
        
        if user:
            # Set session variables
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            flash(f"Welcome back, {user['username']}!", "success")
            
            # Redirect to dashboard for admin, home for normal user
            if user["role"] == "admin":
                return redirect(url_for("dashboard.dashboard"))
            return redirect(url_for("main.index"))
        else:
            flash("Invalid username or password.", "danger")
            
    return render_template("login.html")

@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    # If user is already logged in, redirect
    if "user_id" in session:
        return redirect(url_for("main.index"))

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if not username or not password:
            flash("Username and password are required.", "danger")
            return render_template("register.html")
            
        auth_service = get_auth_service()
        # Create as normal 'user' by default
        success = auth_service.register(username, password, role="user")
        
        if success:
            # Auto login after successful registration
            user = auth_service.login(username, password)
            if user:
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["role"] = user["role"]
                
            flash("Pendaftaran berhasil! Selamat datang.", "success")
            return redirect(url_for("main.index"))
        else:
            flash("Username sudah digunakan. Silakan pilih yang lain.", "danger")

    return render_template("register.html")

@auth_bp.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))
