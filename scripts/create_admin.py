import argparse
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import BaseConfig
from database.db_manager import DatabaseManager
from services.auth_service import AuthService


def create_admin(username, password):
    db = DatabaseManager(BaseConfig.DB_HOST, BaseConfig.DB_USER, BaseConfig.DB_PASS, BaseConfig.DB_NAME)
    auth = AuthService(db)

    existing = auth.get_user_by_username(username)
    if existing and existing["role"] == "admin" and auth.login(username, password):
        print(f"Admin '{username}' already exists. Password verified.")
        return True

    if existing:
        db.execute(
            "UPDATE users SET role = %s, password = %s WHERE username = %s",
            ("admin", generate_password_hash(password), username),
        )
        print(f"User '{username}' promoted to admin and password updated.")
    else:
        if not auth.register(username, password, role="admin"):
            print(f"Failed to create admin '{username}'.")
            return False
        print(f"Admin '{username}' created.")

    user = auth.login(username, password)
    if not user or user["role"] != "admin":
        print("Verification failed: login did not return an admin user.")
        return False

    print(f"Verified login: {user['username']} (role={user['role']})")
    print("Login: http://127.0.0.1:5000/login")
    print("Dashboard: http://127.0.0.1:5000/dashboard")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create or verify an admin user")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="admin123")
    args = parser.parse_args()
    sys.exit(0 if create_admin(args.username, args.password) else 1)
