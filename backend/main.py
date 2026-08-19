import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from . import ai, extraction, matching, rag, resume_parser
from .schemas import (
    ExtractRequest, ExtractResponse, JobPosting, MatchRequest, MatchResponse,
    ChatRequest, ChatResponse,
)

app = FastAPI(title="AI Recruitment Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory "database" — swap for real persistence if you take this further
# ---------------------------------------------------------------------------
JOBS: dict = {}
RESUMES: dict = {}


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Part 1 - Extraction
# ---------------------------------------------------------------------------
@app.post("/api/extract", response_model=ExtractResponse)
def extract_endpoint(req: ExtractRequest):
    if not req.text.strip():
        raise HTTPException(400, "text must not be empty")
    result = extraction.extract(req.text)
    return result


# ---------------------------------------------------------------------------
# Part 2 - Matching
# ---------------------------------------------------------------------------
@app.post("/api/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    content = await file.read()
    try:
        text = resume_parser.parse_resume(file.filename, content)
    except Exception as e:
        raise HTTPException(400, f"Could not parse file: {e}")
    if not text.strip():
        raise HTTPException(400, "No extractable text found in file")

    resume_id = str(uuid.uuid4())
    skills_payload = matching.extract_resume_skills(text)
    roles = matching.suggest_roles(skills_payload)

    RESUMES[resume_id] = {"filename": file.filename, "text": text, "skills": skills_payload}
    rag.index_document(text, "resume", file.filename, doc_id=resume_id)

    return {
        "resume_id": resume_id,
        "filename": file.filename,
        "extracted": skills_payload,
        "suggested_roles": roles,
    }


@app.get("/api/resumes")
def list_resumes():
    return [{"resume_id": rid, "filename": r["filename"], "skills": r["skills"]} for rid, r in RESUMES.items()]


@app.post("/api/jobs")
def create_job(job: JobPosting):
    job_id = job.id or str(uuid.uuid4())
    job_data = job.dict()
    job_data["id"] = job_id
    JOBS[job_id] = job_data
    rag.index_document(job.description, "job", job.title, doc_id=job_id)
    return job_data


@app.get("/api/jobs")
def list_jobs():
    return list(JOBS.values())


@app.post("/api/jobs/load-samples")
def load_sample_jobs():
    import json
    samples_path = Path(__file__).resolve().parent.parent / "data" / "sample_jobs.json"
    if not samples_path.exists():
        raise HTTPException(404, "Sample jobs file not found")
    
    with open(samples_path, "r", encoding="utf-8") as f:
        jobs = json.load(f)
        
    loaded_jobs = []
    for job_data in jobs:
        # Generate new UUID for each loaded job
        job_id = str(uuid.uuid4())
        job_item = {
            "id": job_id,
            "title": job_data["title"],
            "description": job_data["description"],
            "required_skills": job_data.get("required_skills", [])
        }
        JOBS[job_id] = job_item
        rag.index_document(job_item["description"], "job", job_item["title"], doc_id=job_id)
        loaded_jobs.append(job_item)
        
    return loaded_jobs



@app.put("/api/jobs/{job_id}")
def update_job(job_id: str, job: JobPosting):
    if job_id not in JOBS:
        raise HTTPException(404, "job_id not found")
    job_data = job.dict()
    job_data["id"] = job_id
    JOBS[job_id] = job_data
    # Re-index: remove old chunks first, then add updated ones
    rag.store.remove_by_parent(job_id)
    rag.index_document(job.description, "job", job.title, doc_id=job_id)
    return job_data


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "job_id not found")
    del JOBS[job_id]
    # Remove from RAG store
    rag.store.remove_by_parent(job_id)
    return {"message": "Job deleted successfully"}



@app.post("/api/match", response_model=MatchResponse)
def match_endpoint(req: MatchRequest):
    job_description = req.job_description
    required_skills = []

    if req.job_id:
        job = JOBS.get(req.job_id)
        if not job:
            raise HTTPException(404, "job_id not found")
        job_description = job["description"]
        required_skills = job.get("required_skills", [])

    if not job_description:
        raise HTTPException(400, "Provide either job_id or job_description")

    result = matching.match_candidate(req.resume_text, job_description, required_skills)
    return result


@app.post("/api/match/by-resume-id")
def match_by_resume_id(resume_id: str = Form(...), job_id: str = Form(...)):
    resume = RESUMES.get(resume_id)
    job = JOBS.get(job_id)
    if not resume or not job:
        raise HTTPException(404, "resume_id or job_id not found")
    result = matching.match_candidate(resume["text"], job["description"], job.get("required_skills", []))
    return result


# ---------------------------------------------------------------------------
# Part 3 - RAG Recruiter
# ---------------------------------------------------------------------------
@app.post("/api/rag/chat", response_model=ChatResponse)
def rag_chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(400, "message must not be empty")
    result = rag.answer_question(req.session_id, req.message, req.resume_id, req.job_id)
    return {"answer": result["answer"], "sources": result["sources"], "detected_language": None}


@app.post("/api/rag/clear-memory")
def clear_memory(session_id: str = Form(...)):
    ai.clear_history(session_id)
    return {"cleared": True}


@app.get("/api/rag/index-status")
def index_status():
    return {"chunks_indexed": len(rag.store.docs)}


# ---------------------------------------------------------------------------
# Frontend (static files)
# ---------------------------------------------------------------------------
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
