"""
routes package initialization.
"""
from routes.auth_routes import auth_bp
from routes.main_routes import main_bp
from routes.dashboard_routes import dashboard_bp

__all__ = ["auth_bp", "main_bp", "dashboard_bp"]
