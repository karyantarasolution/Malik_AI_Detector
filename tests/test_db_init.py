import pytest

from config import BaseConfig
from database.db_init import init_db


class Config:
    DB_HOST = "localhost"
    DB_USER = "root"
    DB_PASS = ""
    DB_NAME = "ai_image_detector_db"
    SCHEMA_PATH = BaseConfig.SCHEMA_PATH


class FakeCursor:
    def __init__(self):
        self.statements = []

    def execute(self, statement):
        self.statements.append(statement)

    def close(self):
        pass


class FakeConnection:
    def __init__(self):
        self.cursor_obj = FakeCursor()

    def cursor(self):
        return self.cursor_obj

    def commit(self):
        pass

    def is_connected(self):
        return True

    def close(self):
        pass


def test_init_db_rejects_invalid_database_name():
    class BadConfig(Config):
        DB_NAME = "bad-name"

    with pytest.raises(ValueError):
        init_db(BadConfig())


def test_init_db_creates_schema(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(
        "database.db_init.mysql.connector.connect", lambda **kwargs: connection
    )

    init_db(Config())

    statements = " ".join(connection.cursor_obj.statements)
    assert "CREATE DATABASE IF NOT EXISTS `ai_image_detector_db`" in statements
    assert "CREATE TABLE IF NOT EXISTS users" in statements
    assert "CREATE TABLE IF NOT EXISTS analysis_history" in statements
