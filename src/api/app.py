import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import List

# Import the ranking service
from src.api.services.ranking_service import rank_resumes

app = FastAPI()

@app.post("/rank")
async def rank_endpoint(
    job_id: str = Form(None),
    resumes: List[UploadFile] = File([]),
):
    # Basic validation
    if not job_id:
        raise HTTPException(status_code=400, detail="Missing job_id")
    # Allow empty resume list – will return empty ranking
    # No resume files uploaded – allowed, will return empty ranking
    if len(resumes) > 20:
        raise HTTPException(status_code=400, detail="Too many resumes, maximum allowed is 20")
    allowed_ext = {".pdf", ".docx"}
    for upload in resumes:
        ext = os.path.splitext(upload.filename)[1].lower()
        if ext not in allowed_ext:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {upload.filename}")
    try:
        results = await rank_resumes(job_id, resumes)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        # Log could be added here
        raise HTTPException(status_code=500, detail="Internal server error")
    return JSONResponse(content=results)
