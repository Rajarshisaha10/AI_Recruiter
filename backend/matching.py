import math
from typing import Dict, List, Tuple

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from . import ai, extraction

ROLE_SUGGEST_SYSTEM = """You are a senior technical career advisor.
Given a list of a candidate's skills, technologies, and programming languages categorized by technical domain,
suggest 3-5 realistic job roles/titles this person is qualified for.

Return ONLY a JSON object: {"roles": ["Role 1", "Role 2", ...]}. No extra text."""

MATCH_ANALYSIS_SYSTEM = """You are a senior technical recruiting assistant and hiring evaluator.
Your task is to analyze a candidate's resume and evaluate their fit against a job description and required skills list.

CRITICAL SKILL MATCHING RULES:
1. Skills must be matched semantically and case-insensitively. E.g. "FastAPI", "fastapi", and "Fast API" are identical. "React", "ReactJS", and "React.js" are identical. "PostgreSQL", "postgres", and "PSQL" are identical. "K8s" and "Kubernetes" are identical.
2. Review candidate's skills across technical domains (Backend, Frontend, AI/ML, Cloud/DevOps, Data/Databases, Languages).
3. If a candidate demonstrates a required skill in their resume or listed skills, include that skill in "matched_skills". If not present, include it in "missing_skills".

Generate a valid JSON response with the following keys:
- "resume_summary": Concise 2-3 sentence overview of candidate's background, core tech stack, and experience level.
- "domain_analysis": Brief domain-by-domain evaluation (e.g. how they fit backend requirements vs cloud/devops gaps).
- "matched_skills": List of skills from the required skills list that the candidate possesses.
- "missing_skills": List of skills from the required skills list that the candidate lacks.
- "semantic_fit_score": Float between 0.0 and 1.0 representing their overall profile fit for the job duties.
- "reasoning": A structured, 3-4 sentence professional evaluation citing their domain strengths, missing requirements, and clear hiring recommendation.

Return ONLY the JSON object."""


def extract_resume_skills(resume_text: str) -> dict:
    """Run the domain-aware extractor over the candidate's resume."""
    trimmed = resume_text[:4500]
    return extraction.extract(trimmed)


def suggest_roles(skills_payload: dict) -> List[str]:
    flat = (
        skills_payload.get("skill", []) +
        skills_payload.get("technology", []) +
        skills_payload.get("language", [])
    )
    if not flat:
        return ["Software Engineer"]

    try:
        prompt = ChatPromptTemplate.from_messages([
            ("system", ROLE_SUGGEST_SYSTEM),
            ("human", "Candidate skills/technologies/languages: {skills}\n\nSuggest 3-5 suitable job roles:"),
        ])
        chain = prompt | ai.get_chat_model(temperature=0.3) | JsonOutputParser()
        parsed = ai.invoke_chain(chain, {"skills": ", ".join(flat)})
        roles = parsed.get("roles", [])
        if roles:
            return roles
    except Exception:
        pass

    # Heuristic fallback based on canonical terms
    mapping = {
        "AI/ML": "Machine Learning Engineer",
        "Natural Language Processing": "NLP Engineer",
        "Computer Vision": "Computer Vision Engineer",
        "React": "Frontend Developer",
        "FastAPI": "Backend Developer",
        "Flask": "Backend Developer",
        "Django": "Backend Developer",
        "Node.js": "Backend Developer",
        "AWS": "Cloud/DevOps Engineer",
        "Docker": "DevOps Engineer",
        "Kubernetes": "DevOps Engineer",
        "SQL": "Data Analyst",
        "PostgreSQL": "Database Engineer",
        "Python": "Python Developer",
    }
    roles = {mapping[k] for k in mapping if k in flat}
    return sorted(roles) or ["Software Engineer"]


def skill_overlap(candidate_skills: List[str], required_skills: List[str]) -> Tuple[float, List[str], List[str]]:
    """Compute normalized overlap between candidate skills and required skills,
    handling casing (FastAPI vs fastapi) and synonyms."""
    if not required_skills:
        return 0.0, [], []

    # Map candidate skills to canonical forms
    cand_canonical_set = {extraction.normalize_skill(s).lower() for s in candidate_skills if s}

    matched = []
    missing = []

    for req in required_skills:
        req_clean = req.strip()
        if not req_clean:
            continue
        req_norm = extraction.normalize_skill(req_clean).lower()
        if req_norm in cand_canonical_set:
            matched.append(req_clean)
        else:
            missing.append(req_clean)

    score = len(matched) / len(required_skills) if required_skills else 0.0
    return score, matched, missing


def _format_text_val(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        return " ".join(str(v).strip() for v in val if v)
    if isinstance(val, dict):
        parts = []
        for k, v in val.items():
            if isinstance(v, dict):
                sub_parts = []
                for sk, sv in v.items():
                    if isinstance(sv, list) and sv:
                        sub_parts.append(f"{sk}: {', '.join(sv)}")
                    elif isinstance(sv, str) and sv:
                        sub_parts.append(f"{sk}: {sv}")
                if sub_parts:
                    parts.append(f"{k}: ({'; '.join(sub_parts)})")
            elif isinstance(v, list) and v:
                parts.append(f"{k}: {', '.join(v)}")
            elif isinstance(v, str) and v:
                parts.append(f"{k}: {v}")
        return "\n".join(parts) if parts else str(val)
    return str(val).strip()


def match_candidate(resume_text: str, job_description: str, required_skills: List[str] = None) -> dict:
    """Match candidate against a job posting, taking into account domain categorization,
    casing/synonym normalization (e.g. FastAPI / fastapi), and LLM reasoning."""
    required_skills = list(required_skills or [])
    if not required_skills and job_description:
        extracted_job = extraction.extract(job_description)
        required_skills = (
            extracted_job.get("skill", []) +
            extracted_job.get("technology", []) +
            extracted_job.get("language", [])
        )

    extracted = extract_resume_skills(resume_text)
    candidate_all_skills = sorted(
        set(extracted.get("skill", []) + extracted.get("technology", []) + extracted.get("language", []))
    )
    by_domain = {}
    for s in candidate_all_skills:
        dom = extraction.get_skill_domain(s)
        by_domain.setdefault(dom, []).append(s)
    for dom in by_domain:
        by_domain[dom].sort()

    # Format domain skills nicely for the LLM prompt
    domain_lines = []
    for dom, sk_list in by_domain.items():
        domain_lines.append(f"- {dom}: {', '.join(sk_list)}")
    domain_text = "\n".join(domain_lines) if domain_lines else "None explicitly detected"

    # Precompute rule-based normalized skill overlap
    overlap_score, rule_matched, rule_missing = skill_overlap(candidate_all_skills, required_skills)

    parsed = {}
    try:
        prompt = ChatPromptTemplate.from_messages([
            ("system", MATCH_ANALYSIS_SYSTEM),
            (
                "human",
                "Candidate Resume:\n{resume_text}\n\n"
                "Candidate Extracted Skills by Domain:\n{domain_skills}\n\n"
                "Job Description:\n{job_description}\n\n"
                "Required Skills from Job Board:\n{required_skills}\n\n"
                "Generate the matching analysis JSON:",
            ),
        ])
        chain = prompt | ai.get_chat_model(temperature=0.2) | JsonOutputParser()
        parsed = ai.invoke_chain(
            chain,
            {
                "resume_text": resume_text[:4000],
                "domain_skills": domain_text,
                "job_description": job_description[:2000],
                "required_skills": ", ".join(required_skills) if required_skills else "None specified",
            },
        )
    except Exception:
        parsed = {}

    summary = _format_text_val(parsed.get("resume_summary", "Candidate experience analyzed from resume."))
    llm_matched = parsed.get("matched_skills", [])
    if isinstance(llm_matched, str):
        llm_matched = [s.strip() for s in llm_matched.split(",") if s.strip()]
    domain_analysis = _format_text_val(parsed.get("domain_analysis", ""))
    
    try:
        semantic_fit = float(parsed.get("semantic_fit_score", 0.5))
    except (ValueError, TypeError):
        semantic_fit = 0.5

    llm_reasoning = _format_text_val(parsed.get("reasoning", ""))

    # Consolidate matched skills using normalized matching across rule-based and LLM output
    matched_canonical = set()
    for s in rule_matched:
        matched_canonical.add(extraction.normalize_skill(s).lower())
    for s in llm_matched:
        matched_canonical.add(extraction.normalize_skill(s).lower())

    final_matched = []
    final_missing = []

    for req in required_skills:
        req_clean = req.strip()
        if not req_clean:
            continue
        req_norm = extraction.normalize_skill(req_clean).lower()
        if req_norm in matched_canonical:
            final_matched.append(req_clean)
        else:
            final_missing.append(req_clean)

    # Score calculation
    if required_skills:
        final_overlap_score = len(final_matched) / len(required_skills)
        overall = round(0.6 * final_overlap_score + 0.4 * semantic_fit, 3)
    else:
        final_overlap_score = 0.0
        overall = round(semantic_fit, 3)

    # Construct professional structured reasoning
    reasoning_sections = []
    if summary:
        reasoning_sections.append(f"**Candidate Summary**: {summary}")
    if domain_analysis:
        reasoning_sections.append(f"**Domain Skill Alignment**: {domain_analysis}")
    if llm_reasoning:
        reasoning_sections.append(f"**Evaluation & Fit**: {llm_reasoning}")
    elif required_skills:
        reasoning_sections.append(
            f"**Evaluation & Fit**: Candidate matched {len(final_matched)} of {len(required_skills)} required skills "
            f"({', '.join(final_matched) if final_matched else 'None'}). "
            f"Missing: {', '.join(final_missing) if final_missing else 'None'}."
        )

    full_reasoning = "\n\n".join(reasoning_sections)
    roles = suggest_roles(extracted)

    return {
        "overall_score": overall,
        "skill_overlap_score": round(final_overlap_score if required_skills else 0.0, 3),
        "semantic_score": round(semantic_fit, 3),
        "matched_skills": final_matched,
        "missing_skills": final_missing,
        "domain_skills": by_domain,
        "candidate_skills": candidate_all_skills,
        "suggested_roles": roles,
        "reasoning": full_reasoning.strip(),
    }
