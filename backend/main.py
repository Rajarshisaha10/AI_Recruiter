import json
import uuid
from pathlib import Path
from typing import Dict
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

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESUMES_FILE = DATA_DIR / "uploaded_resumes.json"
JOBS_FILE = DATA_DIR / "jobs_store.json"
SAMPLES_FILE = DATA_DIR / "sample_jobs.json"

JOBS: Dict[str, dict] = {}
RESUMES: Dict[str, dict] = {}


def _save_resumes():
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(RESUMES_FILE, "w", encoding="utf-8") as f:
            json.dump(RESUMES, f, indent=2)
    except Exception as e:
        print(f"Error saving resumes: {e}")


def _save_jobs():
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(JOBS_FILE, "w", encoding="utf-8") as f:
            json.dump(JOBS, f, indent=2)
    except Exception as e:
        print(f"Error saving jobs: {e}")


def _init_storage():
    """Load persisted resumes and jobs, or seed sample jobs with stable IDs."""
    global JOBS, RESUMES

    # 1. Load saved jobs
    if JOBS_FILE.exists():
        try:
            with open(JOBS_FILE, "r", encoding="utf-8") as f:
                JOBS = json.load(f)
            for jid, jdata in JOBS.items():
                job_doc = resume_parser.load_text_document(
                    jdata["description"],
                    {"title": jdata["title"], "type": "job", "id": jid},
                )
                rag.index_document(job_doc, "job", jdata["title"], doc_id=jid)
        except Exception as e:
            print(f"Error loading jobs from disk: {e}")

    # 2. If no jobs exist, seed sample jobs with stable deterministic IDs
    if not JOBS and SAMPLES_FILE.exists():
        try:
            with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
                samples = json.load(f)
            for i, s in enumerate(samples):
                stable_id = f"sample-job-{i+1}"
                item = {
                    "id": stable_id,
                    "title": s["title"],
                    "description": s["description"],
                    "required_skills": s.get("required_skills", []),
                }
                JOBS[stable_id] = item
                job_doc = resume_parser.load_text_document(
                    item["description"],
                    {
                        "title": item["title"],
                        "type": "job",
                        "id": stable_id,
                        "required_skills": item["required_skills"],
                    },
                )
                rag.index_document(job_doc, "job", item["title"], doc_id=stable_id)
            _save_jobs()
        except Exception as e:
            print(f"Error seeding sample jobs: {e}")

    # 3. Load saved resumes
    if RESUMES_FILE.exists():
        try:
            with open(RESUMES_FILE, "r", encoding="utf-8") as f:
                RESUMES = json.load(f)
            for rid, rdata in RESUMES.items():
                resume_doc = resume_parser.load_text_document(
                    rdata["text"],
                    {"filename": rdata["filename"], "type": "resume", "id": rid},
                )
                rag.index_document(resume_doc, "resume", rdata["filename"], doc_id=rid)
        except Exception as e:
            print(f"Error loading resumes from disk: {e}")


_init_storage()


@app.get("/health")
def health():
    ollama_ok = ai.is_ollama_alive(timeout=1.0)
    return {
        "status": "ok",
        "ollama": ollama_ok,
        "chat_model": ai.config.CHAT_MODEL,
        "embed_model": ai.config.EMBED_MODEL,
    }


# Part 1 - Extraction
@app.post("/api/extract", response_model=ExtractResponse)
def extract_endpoint(req: ExtractRequest):
    if not req.text.strip():
        raise HTTPException(400, "text must not be empty")
    result = extraction.extract(req.text)
    return result


# Part 2 - Matching
@app.post("/api/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    content = await file.read()
    try:
        # Load the uploaded file into LangChain's Document data structure
        resume_doc = resume_parser.load_resume_document(file.filename, content)
        text = resume_doc.page_content
    except Exception as e:
        raise HTTPException(400, f"Could not parse file: {e}")
    if not text.strip():
        raise HTTPException(400, "No extractable text found in file")

    resume_id = str(uuid.uuid4())
    skills_payload = matching.extract_resume_skills(text)
    roles = matching.suggest_roles(skills_payload)

    RESUMES[resume_id] = {"filename": file.filename, "text": text, "skills": skills_payload}
    _save_resumes()
    rag.index_document(resume_doc, "resume", file.filename, doc_id=resume_id)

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
    _save_jobs()
    job_doc = resume_parser.load_text_document(
        job.description,
        {"title": job.title, "type": "job", "id": job_id, "required_skills": job.required_skills},
    )
    rag.index_document(job_doc, "job", job.title, doc_id=job_id)
    return job_data


@app.get("/api/jobs")
def list_jobs():
    if not JOBS:
        _init_storage()
    return list(JOBS.values())


@app.post("/api/jobs/load-samples")
def load_sample_jobs():
    _init_storage()
    return list(JOBS.values())


@app.put("/api/jobs/{job_id}")
def update_job(job_id: str, job: JobPosting):
    if job_id not in JOBS:
        raise HTTPException(404, "job_id not found")
    job_data = job.dict()
    job_data["id"] = job_id
    JOBS[job_id] = job_data
    _save_jobs()
    # Re-index: remove old chunks first, then add updated ones
    rag.store.remove_by_parent(job_id)
    job_doc = resume_parser.load_text_document(
        job.description,
        {"title": job.title, "type": "job", "id": job_id, "required_skills": job.required_skills},
    )
    rag.index_document(job_doc, "job", job.title, doc_id=job_id)
    return job_data


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "job_id not found")
    del JOBS[job_id]
    _save_jobs()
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
            raise HTTPException(404, "job_id not found. Please select a valid job.")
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
    if not resume:
        raise HTTPException(404, "Resume not found. Please re-upload or select the candidate again.")
    if not job:
        raise HTTPException(404, "Job posting not found. Please re-select the job role.")

    result = matching.match_candidate(resume["text"], job["description"], job.get("required_skills", []))
    return result


# Part 3 - RAG Recruiter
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


# Frontend (static files)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
