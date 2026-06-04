import os
import tempfile
from typing import List

from fastapi import UploadFile

# Import existing ML utilities
from src.core.ML.resume_classifier import classify_resume
from src.core.ML.resume_sorter import get_tf_idf_cosine_similarity
from src.core.utils.read_pdf import read_native_pdf
from src.core.utils.read_docx import read_docx_file


def _read_resume_file(file_path: str) -> str:
    """Read a PDF or DOCX file and return its text content."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return read_native_pdf(file_path)
    if ext == ".docx":
        return read_docx_file(file_path)
    raise ValueError(f"Unsupported file extension: {ext}")


from fastapi import HTTPException

async def rank_resumes(job_id: str, resume_files: List[UploadFile]):
    """Rank resumes against a job description.

    Returns a list of dicts: {"filename": <str>, "score": <float>}, sorted descending.
    """
    # Locate job description file
    job_path = os.path.join("data", f"job_description_{job_id}.txt")
    if not os.path.exists(job_path):
        raise FileNotFoundError(f"Job description '{job_id}' not found")
    # Read job description text
    with open(job_path, "r", encoding="utf-8") as f:
        job_description = f.read()

    # Save uploaded files to a temporary directory for processing
    with tempfile.TemporaryDirectory() as tmpdir:
        saved_paths = []
        for upload in resume_files:
            filename = upload.filename
            dest_path = os.path.join(tmpdir, filename)
            # Write file content to disk
            with open(dest_path, "wb") as out_fp:
                content = await upload.read()
                if len(content) > 5 * 1024 * 1024:
                    raise HTTPException(status_code=400, detail=f"File '{filename}' exceeds 5 MB size limit")
                out_fp.write(content)
            saved_paths.append(dest_path)

        # Shortlist resumes using existing classifier (expects a directory)
        shortlisted = classify_resume(tmpdir)
        # Filter saved_paths to only those shortlisted
        shortlisted_paths = [p for p in saved_paths if os.path.basename(p) in shortlisted]
        if not shortlisted_paths:
            # No resumes passed the classifier; return empty list
            return []

        # Read resume texts
        resume_texts = []
        resume_names = []
        for path in shortlisted_paths:
            resume_names.append(os.path.basename(path))
            resume_texts.append(_read_resume_file(path))

        # Compute cosine similarity scores
        scores = get_tf_idf_cosine_similarity(job_description, resume_texts)
        # Pair filenames with scores and sort descending
        ranked = [
            {"filename": name, "score": round(score * 100, 2)}
            for name, score in zip(resume_names, scores)
        ]
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked
