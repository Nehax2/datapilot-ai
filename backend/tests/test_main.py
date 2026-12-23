from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "project": "DataPilot",
        "status": "running",
        "version": app.version
    }


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy"
    }


def test_invalid_endpoint():
    response = client.get("/invalid-endpoint")

    assert response.status_code == 404