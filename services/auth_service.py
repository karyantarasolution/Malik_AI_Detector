"""
services/auth_service.py
========================
Service layer for Authentication operations.
Encapsulates all logic related to user registration, login, and password hashing.
"""

from typing import Optional, Dict
from werkzeug.security import generate_password_hash, check_password_hash
from database.db_manager import DatabaseManager


class AuthService:
    """Handles authentication business logic."""

    def __init__(self, db_manager: DatabaseManager):
        """Initialize the AuthService.

        Args:
            db_manager: DatabaseManager instance.
        """
        self.db = db_manager

    def get_user_by_id(self, user_id: int) -> Optional[Dict]:
        """Retrieve a user by their ID."""
        query = "SELECT id, username, role FROM users WHERE id = %s"
        row = self.db.fetch_one(query, (user_id,))
        if row:
            return dict(row)
        return None

    def get_user_by_username(self, username: str) -> Optional[Dict]:
        """Retrieve a user by their username (includes password hash for verification)."""
        query = "SELECT id, username, password, role FROM users WHERE username = %s"
        row = self.db.fetch_one(query, (username,))
        if row:
            return dict(row)
        return None

    def login(self, username: str, password: str) -> Optional[Dict]:
        """Verify user credentials.

        Args:
            username: User's username.
            password: User's plain text password.

        Returns:
            Dictionary with user details if successful, None otherwise.
        """
        user = self.get_user_by_username(username)
        if user and check_password_hash(user["password"], password):
            # Do not return the password hash
            return {
                "id": user["id"],
                "username": user["username"],
                "role": user["role"]
            }
        return None

    def register(self, username: str, password: str, role: str = "user") -> bool:
        """Register a new user.

        Args:
            username: Desired username.
            password: Plain text password.
            role: User role ('user' or 'admin').

        Returns:
            True if registration is successful, False if username already exists.
        """
        # Check if username exists
        if self.get_user_by_username(username):
            return False

        hashed_password = generate_password_hash(password)
        query = "INSERT INTO users (username, password, role) VALUES (%s, %s, %s)"
        
        try:
            self.db.execute(query, (username, hashed_password, role))
            return True
        except Exception as e:
            print(f"Error during registration: {e}")
            return False
