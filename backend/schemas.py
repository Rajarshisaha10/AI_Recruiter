from pydantic import BaseModel, Field
from typing import List, Optional


class ExtractRequest(BaseModel):
    text: str = Field(..., description="Conversational description of experience/skills")


class ExtractResponse(BaseModel):
    skill: List[str] = []
    technology: List[str] = []
    language: List[str] = []
    raw_text: str = ""


class JobPosting(BaseModel):
    id: Optional[str] = None
    title: str
    description: str
    required_skills: List[str] = []


class MatchRequest(BaseModel):
    resume_text: str
    job_id: Optional[str] = None
    job_description: Optional[str] = None


class MatchResponse(BaseModel):
    overall_score: float
    skill_overlap_score: float
    semantic_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    suggested_roles: List[str]
    reasoning: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    resume_id: Optional[str] = None
    job_id: Optional[str] = None
    language_hint: Optional[str] = None  # e.g. "auto", "en", "hi", "ta"


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = []
    detected_language: Optional[str] = None
