import pytest
from werkzeug.security import generate_password_hash


class FakeDB:
    def __init__(self):
        self.users = {
            1: {
                "id": 1,
                "username": "admin",
                "password": generate_password_hash("admin123"),
                "role": "admin",
                "created_at": "2026-01-01 00:00:00",
            },
            2: {
                "id": 2,
                "username": "user_guest",
                "password": generate_password_hash("guest123"),
                "role": "user",
                "created_at": "2026-01-01 00:00:00",
            },
        }
        self.uploads = {}
        self.analysis_history = []

    def fetch_one(self, query, params=()):
        normalized = " ".join(query.split())
        if "FROM users WHERE username" in normalized:
            for user in self.users.values():
                if user["username"] == params[0]:
                    return dict(user)
            return None
        if "FROM users WHERE id" in normalized:
            user = self.users.get(int(params[0]))
            return dict(user) if user else None
        return None

    def fetch_all(self, query, params=()):
        return []

    def execute(self, query, params=()):
        normalized = " ".join(query.split())
        if "INSERT INTO users" in normalized:
            user_id = max(self.users) + 1
            self.users[user_id] = {
                "id": user_id,
                "username": params[0],
                "password": params[1],
                "role": params[2],
                "created_at": "2026-01-01 00:00:00",
            }
        elif "UPDATE users SET role" in normalized:
            for user in self.users.values():
                if user["username"] == params[2]:
                    user["role"] = params[0]
                    user["password"] = params[1]
        elif "INSERT INTO uploads" in normalized:
            upload_id = max(self.uploads, default=0) + 1
            self.uploads[upload_id] = {
                "id": upload_id,
                "user_id": params[0],
                "filename": params[1],
                "filepath": params[2],
            }
            return upload_id
        elif "INSERT INTO analysis_history" in normalized:
            self.analysis_history.append(
                {
                    "upload_id": params[0],
                    "prediction_class": params[1],
                    "confidence_score": params[2],
                }
            )
        elif "DELETE FROM uploads" in normalized:
            self.uploads.pop(int(params[0]), None)
        return 1

    def insert_and_get_id(self, query, params=()):
        return self.execute(query, params)


class FakeClassifier:
    def predict(self, filepath):
        return "Real Image", 80.0


@pytest.fixture
def fake_db():
    return FakeDB()


@pytest.fixture
def app(monkeypatch, fake_db):
    monkeypatch.setattr(
        "database.db_manager.DatabaseManager", lambda *args, **kwargs: fake_db
    )
    monkeypatch.setattr(
        "models.cnn_classifier.CNNClassifier.load_model", lambda self: None
    )
    from app import create_app

    application = create_app("testing")
    application.extensions["db"] = fake_db
    application.classifier = FakeClassifier()
    return application


@pytest.fixture
def client(app):
    return app.test_client()
