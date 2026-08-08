import mysql.connector
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import BaseConfig

BASE_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = BASE_DIR / 'database' / 'schema.sql'

def init_db():
    """
    Initialize the MySQL database using schema.sql.
    Creates the database if it doesn't exist.
    """
    try:
        # Connect to MySQL server (without database)
        conn = mysql.connector.connect(
            host=BaseConfig.DB_HOST,
            user=BaseConfig.DB_USER,
            password=BaseConfig.DB_PASS
        )
        cursor = conn.cursor()
        
        # Create Database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {BaseConfig.DB_NAME}")
        cursor.execute(f"USE {BaseConfig.DB_NAME}")
        
        # Read and execute schema
        with open(SCHEMA_PATH, 'r', encoding='utf-8') as f:
            sql_script = f.read()
            
        # mysql-connector-python executescript equivalent
        for statement in sql_script.split(';'):
            if statement.strip():
                cursor.execute(statement)
                
        conn.commit()
        print(f"MySQL Database '{BaseConfig.DB_NAME}' initialized successfully.")
        
    except mysql.connector.Error as err:
        print(f"Error initializing MySQL Database: {err}")
    finally:
        if 'cursor' in locals() and cursor:
            cursor.close()
        if 'conn' in locals() and conn.is_connected():
            conn.close()

if __name__ == '__main__':
    init_db()
