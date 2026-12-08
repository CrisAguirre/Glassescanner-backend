import os

os.environ["ENVIRONMENT"] = "test"
os.environ["MONGODB_URI"] = ""
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000"

from fastapi.testclient import TestClient

from app.main import app

c = TestClient(app)


def _login(password="gpv26*"):  # noqa: S107 - credencial de prueba solicitada
    return c.post("/auth/login", json={"username": "admin", "password": password})


def test_login_admin():
    r = _login()
    assert r.status_code == 200
    data = r.json()
    assert data["token_type"] == "bearer"
    assert data["access_token"]
    assert data["user"] == {"username": "admin", "role": "admin"}


def test_login_wrong_password():
    r = _login("incorrecta")
    assert r.status_code == 401
    assert "incorrectos" in r.json()["detail"]


def test_me_and_logout():
    token = _login().json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    me = c.get("/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "admin"
    assert c.post("/auth/logout", headers=headers).status_code == 200
    assert c.get("/auth/me", headers=headers).status_code == 401


def test_me_requires_token():
    assert c.get("/auth/me").status_code == 401
