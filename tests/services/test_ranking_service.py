import os
import asyncio
import tempfile
from io import BytesIO
from unittest.mock import patch

from src.api.services.ranking_service import rank_resumes

def test_rank_resumes_returns_sorted_results():
    # Prepare a temporary job description file
    job_id = "testjd"
    job_dir = os.path.abspath("data")
    os.makedirs(job_dir, exist_ok=True)
    job_path = os.path.join(job_dir, f"job_description_{job_id}.txt")
    with open(job_path, "w", encoding="utf-8") as f:
        f.write("sample job description text")

    # Create a dummy UploadFile (FastAPI's UploadFile)
    from starlette.datastructures import UploadFile
    pdf_content = b"%PDF-1.4 dummy"
    upload = UploadFile(filename="resume1.pdf", file=BytesIO(pdf_content))

    # Mock classify_resume to include the uploaded file and mock similarity scores
    with patch("src.api.services.ranking_service.classify_resume") as mock_classify, \
         patch("src.api.services.ranking_service.get_tf_idf_cosine_similarity") as mock_sim:
        mock_classify.return_value = ["resume1.pdf"]
        mock_sim.return_value = [0.85]
        result = asyncio.run(rank_resumes(job_id, [upload]))
        assert result == [{"filename": "resume1.pdf", "score": 85.0}]
