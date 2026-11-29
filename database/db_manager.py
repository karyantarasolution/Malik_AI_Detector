"""
database/db_manager.py
======================
OOP wrapper for MySQL database connections and queries.
Follows the Singleton pattern for the database connection manager
or can be instantiated per request.
"""

import itertools
import mysql.connector
from mysql.connector import pooling
from typing import List, Dict, Any, Optional, Tuple

_pool_names = itertools.count(1)

class DatabaseManager:
    """Manages MySQL database connections and executes queries safely."""

    def __init__(self, host: str, user: str, password: str, database: str):
        """Initialize the DatabaseManager with MySQL connection pool.
        
        Args:
            host: MySQL host.
            user: MySQL user.
            password: MySQL password.
            database: Target database.
        """
        self.pool = mysql.connector.pooling.MySQLConnectionPool(
            pool_name=f"aiid_pool_{next(_pool_names)}",
            pool_size=5,
            pool_reset_session=True,
            host=host,
            user=user,
            password=password,
            database=database
        )
        
    def get_connection(self):
        """Get a connection from the pool."""
        return self.pool.get_connection()

    def fetch_all(self, query: str, params: Tuple = ()) -> List[Dict[str, Any]]:
        """Execute a SELECT query and fetch all results.
        
        Args:
            query: SQL query string.
            params: Tuple of parameters for the query.
            
        Returns:
            List of dictionaries (rows).
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query, params)
            return cursor.fetchall()
        finally:
            if 'cursor' in locals():
                cursor.close()
            conn.close()

    def fetch_one(self, query: str, params: Tuple = ()) -> Optional[Dict[str, Any]]:
        """Execute a SELECT query and fetch a single result.
        
        Args:
            query: SQL query string.
            params: Tuple of parameters for the query.
            
        Returns:
            A single dictionary row or None.
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query, params)
            return cursor.fetchone()
        finally:
            if 'cursor' in locals():
                cursor.close()
            conn.close()

    def execute(self, query: str, params: Tuple = ()) -> int:
        """Execute an INSERT, UPDATE, or DELETE query.
        
        Args:
            query: SQL query string.
            params: Tuple of parameters for the query.
            
        Returns:
            Number of rows affected (rowcount).
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            conn.commit()
            return cursor.rowcount
        finally:
            if 'cursor' in locals():
                cursor.close()
            conn.close()

    def insert_and_get_id(self, query: str, params: Tuple = ()) -> int:
        """Execute an INSERT query and return the new row's ID.
        
        Args:
            query: SQL INSERT query string.
            params: Tuple of parameters for the query.
            
        Returns:
            The ID of the newly inserted row (lastrowid).
        """
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            conn.commit()
            return cursor.lastrowid
        finally:
            if 'cursor' in locals():
                cursor.close()
            conn.close()
