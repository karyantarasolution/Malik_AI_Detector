import sqlite3
import mysql.connector
import sys
from pathlib import Path

# Add the parent directory to Python path so we can import config
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import BaseConfig

def migrate():
    # 1. Connect to SQLite
    print(f"Connecting to SQLite: {BaseConfig.DB_PATH}")
    if not Path(BaseConfig.DB_PATH).exists():
        print("SQLite database not found. Nothing to migrate.")
        return

    sqlite_conn = sqlite3.connect(BaseConfig.DB_PATH)
    sqlite_conn.row_factory = sqlite3.Row
    sqlite_cursor = sqlite_conn.cursor()

    # 2. Connect to MySQL
    print(f"Connecting to MySQL: {BaseConfig.DB_NAME}")
    try:
        mysql_conn = mysql.connector.connect(
            host=BaseConfig.DB_HOST,
            user=BaseConfig.DB_USER,
            password=BaseConfig.DB_PASS,
            database=BaseConfig.DB_NAME
        )
        mysql_cursor = mysql_conn.cursor()
    except Exception as e:
        print(f"Failed to connect to MySQL: {e}")
        return

    # Helper function to migrate a table
    def migrate_table(table_name, insert_query, column_names):
        print(f"Migrating table '{table_name}'...")
        sqlite_cursor.execute(f"SELECT * FROM {table_name}")
        rows = sqlite_cursor.fetchall()
        
        if not rows:
            print(f"  -> Table '{table_name}' is empty. Skipping.")
            return

        # Disable foreign key checks for bulk insert
        mysql_cursor.execute("SET FOREIGN_KEY_CHECKS=0;")
        
        inserted_count = 0
        for row in rows:
            # We map precision to precision_score for model_metrics if needed
            values = []
            for col in column_names:
                if table_name == 'model_metrics' and col == 'precision_score':
                    values.append(row['precision'])
                else:
                    try:
                        values.append(row[col])
                    except IndexError:
                        print(f"IndexError for column '{col}' in table '{table_name}'. Keys: {list(row.keys())}")
                        values.append(None)
            
            try:
                mysql_cursor.execute(insert_query, values)
                inserted_count += 1
            except mysql.connector.IntegrityError as e:
                # Likely duplicate primary key (ID already exists), so we ignore/skip
                pass
            except Exception as e:
                print(f"  -> Error inserting row {dict(row)}: {e}")

        mysql_cursor.execute("SET FOREIGN_KEY_CHECKS=1;")
        mysql_conn.commit()
        print(f"  -> Migrated {inserted_count} rows into '{table_name}'.")

    # Migration Definitions
    tables = [
        {
            "name": "users",
            "columns": ["id", "username", "password", "role", "created_at"],
            "query": "INSERT INTO users (id, username, password, role, created_at) VALUES (%s, %s, %s, %s, %s)"
        },
        {
            "name": "datasets",
            "columns": ["id", "name", "description", "total_images", "created_at"],
            "query": "INSERT INTO datasets (id, name, description, total_images, created_at) VALUES (%s, %s, %s, %s, %s)"
        },
        {
            "name": "uploads",
            "columns": ["id", "user_id", "filename", "filepath", "upload_timestamp"],
            "query": "INSERT INTO uploads (id, user_id, filename, filepath, upload_timestamp) VALUES (%s, %s, %s, %s, %s)"
        },
        {
            "name": "analysis_history",
            "columns": ["id", "upload_id", "prediction_class", "confidence_score", "analysis_timestamp"],
            "query": "INSERT INTO analysis_history (id, upload_id, prediction_class, confidence_score, analysis_timestamp) VALUES (%s, %s, %s, %s, %s)"
        },
        {
            "name": "model_metrics",
            "columns": ["id", "model_version", "accuracy", "precision_score", "recall", "f1_score", "test_date"],
            "query": "INSERT INTO model_metrics (id, model_version, accuracy, precision_score, recall, f1_score, test_date) VALUES (%s, %s, %s, %s, %s, %s, %s)"
        }
    ]

    for table in tables:
        migrate_table(table["name"], table["query"], table["columns"])

    sqlite_conn.close()
    mysql_cursor.close()
    mysql_conn.close()
    print("Migration completed successfully!")

if __name__ == '__main__':
    migrate()
