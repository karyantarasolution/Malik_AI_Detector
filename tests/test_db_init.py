import os
import sys
import unittest
from pathlib import Path


class DatabaseInitializationTests(unittest.TestCase):
    def test_init_db_creates_database_in_database_directory(self):
        project_root = Path(__file__).resolve().parents[1]
        db_path = project_root / 'database' / 'database.db'

        if db_path.exists():
            db_path.unlink()

        sys.path.insert(0, str(project_root))
        from database import db_init

        db_init.init_db()

        self.assertTrue(db_path.exists(), 'database/database.db should be created by db_init')


if __name__ == '__main__':
    unittest.main()
