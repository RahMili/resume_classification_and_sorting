from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import List

# Import the ranking service
from src.api.services.ranking_service import rank_resumes

app = FastAPI()

@app.post("/rank")
async def rank_endpoint(
    job_id: str = Form(...),
    resumes: List[UploadFile] = File(...)
):
    # Basic validation
    if not job_id:
        raise HTTPException(status_code=400, detail="Missing job_id")
    if not resumes:
        raise HTTPException(status_code=400, detail="No resume files uploaded")
    allowed_ext = {".pdf", ".docx"}
    for r in resumes:
        ext = r.filename.lower().rsplit('.', 1)[-1]
        if f".{ext}" not in allowed_ext:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {r.filename}")
        # Optional size check (5 MB limit per file)
        # FastAPI does not provide size directly; we trust client or enforce later.
    try:
        results = await rank_resumes(job_id, resumes)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        # Log could be added here
        raise HTTPException(status_code=500, detail="Internal server error")
    return JSONResponse(content=results)
