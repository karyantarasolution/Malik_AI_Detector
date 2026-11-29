import io

from PIL import Image


def make_image():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(buffer, format="JPEG")
    buffer.seek(0)
    return (buffer, "sample.jpg")


def test_admin_login_redirects_to_dashboard(client):
    response = client.post(
        "/login", data={"username": "admin", "password": "admin123"}
    )
    assert response.status_code == 302
    assert response.headers["Location"] == "/dashboard"


def test_normal_user_login_redirects_to_home(client):
    response = client.post(
        "/login", data={"username": "user_guest", "password": "guest123"}
    )
    assert response.status_code == 302
    assert response.headers["Location"] == "/"


def test_dashboard_requires_login(client):
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert response.headers["Location"] == "/login"


def test_non_admin_cannot_access_dashboard(client):
    client.post("/login", data={"username": "user_guest", "password": "guest123"})
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert response.headers["Location"] == "/"


def test_demoted_admin_loses_access(client, fake_db):
    client.post("/login", data={"username": "admin", "password": "admin123"})
    fake_db.users[1]["role"] = "user"
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert response.headers["Location"] == "/"


def test_logout_requires_post(client):
    assert client.get("/logout").status_code == 405
    client.post("/login", data={"username": "admin", "password": "admin123"})
    response = client.post("/logout")
    assert response.status_code == 302
    assert response.headers["Location"] == "/login"


def test_register_rejects_password_mismatch(client):
    response = client.post(
        "/register",
        data={
            "username": "new_user",
            "password": "password123",
            "confirm_password": "different123",
        },
    )
    assert response.status_code == 200
    assert b"Password dan konfirmasi tidak sama." in response.data


def test_register_rejects_short_password(client):
    response = client.post(
        "/register",
        data={
            "username": "new_user",
            "password": "short",
            "confirm_password": "short",
        },
    )
    assert response.status_code == 200
    assert b"Password minimal 8 karakter." in response.data


def test_upload_requires_login(client):
    response = client.post("/upload", data={"file": make_image()})
    assert response.status_code == 302
    assert response.headers["Location"] == "/login"


def test_upload_without_model_is_rejected(client, app):
    app.classifier = None
    client.post("/login", data={"username": "user_guest", "password": "guest123"})
    response = client.post("/upload", data={"file": make_image()})
    assert response.status_code == 302
    assert response.headers["Location"] == "/"


def test_upload_creates_history(client, fake_db):
    client.post("/login", data={"username": "user_guest", "password": "guest123"})
    response = client.post("/upload", data={"file": make_image()})
    assert response.status_code == 200
    assert b"Analysis Result" in response.data
    assert len(fake_db.analysis_history) == 1
    assert len(fake_db.uploads) == 1
