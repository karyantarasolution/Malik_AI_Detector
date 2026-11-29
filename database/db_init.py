import re
import mysql.connector
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import BaseConfig

BASE_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = BASE_DIR / 'database' / 'schema.sql'

def init_db(config=None):
    cfg = config or BaseConfig

    def value(name):
        if isinstance(cfg, dict):
            return cfg[name]
        return getattr(cfg, name)

    db_name = value("DB_NAME")
    if not re.fullmatch(r"[A-Za-z0-9_]+", db_name):
        raise ValueError(f"Invalid database name: {db_name}")

    conn = None
    cursor = None
    try:
        conn = mysql.connector.connect(
            host=value("DB_HOST"),
            user=value("DB_USER"),
            password=value("DB_PASS")
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}`")
        cursor.execute(f"USE `{db_name}`")

        with open(value("SCHEMA_PATH"), 'r', encoding='utf-8') as f:
            sql_script = f.read()

        for statement in sql_script.split(';'):
            if statement.strip():
                cursor.execute(statement)

        conn.commit()
        print(f"MySQL Database '{db_name}' initialized successfully.")
    except mysql.connector.Error as err:
        raise RuntimeError(f"Database initialization failed: {err}") from err
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None and conn.is_connected():
            conn.close()

if __name__ == '__main__':
    init_db()
