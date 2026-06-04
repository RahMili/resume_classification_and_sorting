import io
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)

def test_missing_job_id():
    response = client.post("/rank", data={}, files={})
    # FastAPI returns 422 Unprocessable Entity when required form data is missing
    assert response.status_code == 422

def test_invalid_file_type():
    files = {"resumes": ("test.txt", b"dummy", "text/plain")}
    data = {"job_id": "sample"}
    response = client.post("/rank", data=data, files=files)
    assert response.status_code == 400
    assert "Unsupported file type" in response.text

def test_successful_ranking():
    with patch("src.api.services.ranking_service.rank_resumes") as mock_rank:
        mock_rank.return_value = [{"filename": "resume1.pdf", "score": 85.0}]
        files = {"resumes": ("resume1.pdf", b"%PDF-1.4 dummy", "application/pdf")}
        data = {"job_id": "sample"}
        response = client.post("/rank", data=data, files=files)
        assert response.status_code == 200
        assert response.json() == [{"filename": "resume1.pdf", "score": 85.0}]
