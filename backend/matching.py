"""
Part 2 - Matching
- Extract skills from full resumes automatically (reuses Part 1 extractor)
- Suggest suitable job roles automatically
- Match candidates to job descriptions automatically (scored)
"""
import math
from typing import List

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from . import ai, extraction

ROLE_SUGGEST_SYSTEM = """You are a career advisor. Given a flat list of a candidate's skills,
technologies, and languages, suggest 3-5 job roles/titles this person is realistically suited for.
Return ONLY a JSON object: {"roles": ["Role 1", "Role 2", ...]}. No prose."""

MATCH_REASONING_SYSTEM = """You are a recruiting assistant. Given a candidate's extracted skills
and a job description, write a short (3-5 sentence) plain-English assessment of the candidate's
fit for the role: strengths, gaps, and an overall verdict. Be specific and balanced. Do not repeat
the raw lists verbatim; synthesize them into a judgment."""


def extract_resume_skills(resume_text: str) -> dict:
    """Run the Part 1 extractor over the whole resume (chunked lightly to help the LLM)."""
    # For long resumes, keep the prompt sane by trimming to ~4000 chars.
    trimmed = resume_text[:4000]
    return extraction.extract(trimmed)


def suggest_roles(skills_payload: dict) -> List[str]:
    flat = skills_payload.get("skill", []) + skills_payload.get("technology", []) + skills_payload.get("language", [])
    if not flat:
        return []
    try:
        prompt = ChatPromptTemplate.from_messages([
            ("system", ROLE_SUGGEST_SYSTEM),
            ("human", "Candidate skills/technologies/languages: {skills}\nSuggest roles:"),
        ])
        chain = prompt | ai.get_chat_model(temperature=0.3) | JsonOutputParser()
        parsed = ai.invoke_chain(chain, {"skills": ", ".join(flat)})
        roles = parsed.get("roles", [])
        if roles:
            return roles
    except ai.OllamaError:
        pass
    # heuristic fallback
    mapping = {
        "ai/ml": "Machine Learning Engineer", "nlp": "NLP Engineer", "computer vision": "Computer Vision Engineer",
        "react": "Frontend Developer", "fastapi": "Backend Developer", "flask": "Backend Developer",
        "django": "Backend Developer", "aws": "Cloud/DevOps Engineer", "docker": "DevOps Engineer",
        "kubernetes": "DevOps Engineer", "sql": "Data Analyst", "python": "Software Engineer",
    }
    lower_flat = [f.lower() for f in flat]
    roles = {mapping[k] for k in mapping if k in lower_flat}
    return sorted(roles) or ["Software Engineer"]


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def skill_overlap(candidate_skills: List[str], required_skills: List[str]) -> (float, List[str], List[str]):
    cand_l = {s.lower().strip() for s in candidate_skills}
    req_l = [s.lower().strip() for s in required_skills]
    if not req_l:
        return 0.0, [], []
    matched = [s for s in req_l if s in cand_l]
    missing = [s for s in req_l if s not in cand_l]
    score = len(matched) / len(req_l)
    return score, matched, missing


def match_candidate(resume_text: str, job_description: str, required_skills: List[str] = None) -> dict:
    skills_payload = extract_resume_skills(resume_text)
    flat_candidate_skills = (
        skills_payload.get("skill", []) + skills_payload.get("technology", []) + skills_payload.get("language", [])
    )

    required_skills = required_skills or []
    overlap_score, matched, missing = skill_overlap(flat_candidate_skills, required_skills)

    try:
        emb_resume = ai.embed(resume_text[:4000])
        emb_job = ai.embed(job_description[:4000])
        semantic_score = max(0.0, _cosine(emb_resume, emb_job))
    except ai.OllamaError:
        semantic_score = 0.0

    overall = round(0.5 * overlap_score + 0.5 * semantic_score, 3) if required_skills else round(semantic_score, 3)

    try:
        prompt = ChatPromptTemplate.from_messages([
            ("system", MATCH_REASONING_SYSTEM),
            (
                "human",
                "Candidate skills: {candidate_skills}\n\n"
                "Job description: {job_description}\n\n"
                "Overall fit score (0-1): {overall}\nWrite the assessment:",
            ),
        ])
        chain = prompt | ai.get_chat_model(temperature=0.4) | StrOutputParser()
        reasoning = ai.invoke_chain(
            chain,
            {
                "candidate_skills": ", ".join(flat_candidate_skills) or "none extracted",
                "job_description": job_description[:2000],
                "overall": overall,
            },
        )
    except ai.OllamaError:
        reasoning = (
            f"(Offline heuristic) Candidate matched {len(matched)}/{len(required_skills) or 1} required skills. "
            f"Semantic similarity between resume and job description: {semantic_score:.2f}."
        )

    roles = suggest_roles(skills_payload)

    return {
        "overall_score": overall,
        "skill_overlap_score": round(overlap_score, 3),
        "semantic_score": round(semantic_score, 3),
        "matched_skills": matched,
        "missing_skills": missing,
        "suggested_roles": roles,
        "reasoning": reasoning.strip(),
    }
