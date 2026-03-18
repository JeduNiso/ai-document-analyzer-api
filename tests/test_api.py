from io import BytesIO
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "AI Document Analyzer is running"}


def test_analyze_file_success():
    mock_result = "Summary: Test document.\nKey points: Testing.\nSentiment: Neutral."
    with patch("app.api.analyze_text", return_value=mock_result):
        file_content = b"This is a test document for analysis."
        response = client.post(
            "/analyze",
            files={"file": ("test.txt", BytesIO(file_content), "text/plain")},
        )
    assert response.status_code == 200
    assert response.json() == {"result": mock_result}


def test_analyze_file_missing():
    response = client.post("/analyze")
    assert response.status_code == 422


def test_analyze_file_empty():
    mock_result = "Summary: Empty document."
    with patch("app.api.analyze_text", return_value=mock_result):
        response = client.post(
            "/analyze",
            files={"file": ("empty.txt", BytesIO(b""), "text/plain")},
        )
    assert response.status_code == 200
    assert response.json() == {"result": mock_result}


def test_analyze_json_success():
    mock_result = "Summary: Test.\nKey points: Point 1.\nSentiment: Positive."
    with patch("app.api.analyze_text", return_value=mock_result):
        response = client.post(
            "/analyze-json",
            json={"text": "This is a test document."},
        )
    assert response.status_code == 200
    assert response.json() == {"result": mock_result}


def test_analyze_json_missing_text():
    response = client.post("/analyze-json", json={})
    assert response.status_code == 422


def test_analyze_json_empty_body():
    response = client.post("/analyze-json")
    assert response.status_code == 422
