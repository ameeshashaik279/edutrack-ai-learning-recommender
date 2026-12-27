from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "EduTrack Recommendation API is running"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_student_recommendations():
    response = client.get("/recommendations/STU0001?top_n=5")
    assert response.status_code == 200

    data = response.json()
    assert data["student_id"] == "STU0001"
    assert data["count"] == 5
    assert len(data["recommendations"]) == 5


def test_invalid_student_returns_404():
    response = client.get("/recommendations/INVALID_STUDENT")
    assert response.status_code == 404


def test_top_n_validation():
    response = client.get("/recommendations/STU0001?top_n=0")
    assert response.status_code == 422
