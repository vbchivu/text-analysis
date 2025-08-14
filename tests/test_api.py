import json
import pytest
from app import app as flask_app


@pytest.fixture
def client():
    with flask_app.test_client() as c:
        yield c


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json().get("status") == "ok"


def test_analyze(client):
    res = client.post(
        "/analyze",
        data=json.dumps({"sentence": "I love the Eiffel Tower!"}),
        content_type="application/json",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "sentiment" in data and "keywords" in data and "wordImpact" in data
    assert data["sentiment"]["label"] in ("POSITIVE", "NEGATIVE")
