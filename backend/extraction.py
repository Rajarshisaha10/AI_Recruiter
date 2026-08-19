"""
Part 1 - Extraction (spaCy version — no LLM call involved)

Input: conversational text ("I worked in the AI/ML department with CNNs using Python")
Output: {"skill": [...], "technology": [...], "language": [...]}

Approach:
  - spaCy tokenizes the input.
  - A PhraseMatcher looks up curated multi-word and single-word terms
    (skills, technologies, languages) against the lowercased token stream,
    so "Web Development", "Node.js", "C++" etc. match as whole phrases,
    not by fragile substring checks.
  - Matches are deduplicated, longest-span-wins for overlaps, and mapped
    to a nicer display casing (e.g. "cnn" -> "CNN", "ai/ml" -> "AI/ML").

This is fully local and deterministic — nothing here calls Ollama or any
other LLM. `backend/matching.py` and `backend/rag.py` still use the LLM
client for role suggestions, semantic matching, and the RAG chat, but pure
extraction no longer depends on it.
"""
from functools import lru_cache

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc

# ---------------------------------------------------------------------------
# Term banks. Keys are canonical lowercase forms; extend these freely.
# ---------------------------------------------------------------------------
SKILL_TERMS = [
    "ai/ml", "ai", "ml", "machine learning", "deep learning", "artificial intelligence",
    "web development", "backend development", "frontend development", "full stack development",
    "data analysis", "data science", "data engineering", "devops", "cloud computing",
    "nlp", "natural language processing", "computer vision", "mlops", "cybersecurity",
    "mobile development", "game development", "ui/ux design", "database administration",
    "site reliability engineering", "quality assurance", "product management",
]

TECH_TERMS = [
    "cnn", "rnn", "lstm", "gan", "transformer", "bert", "gpt", "llm",
    "react", "react native", "angular", "vue", "next.js", "node.js", "express",
    "django", "flask", "fastapi", "spring", "spring boot", ".net",
    "docker", "kubernetes", "terraform", "ansible", "jenkins", "github actions",
    "tensorflow", "pytorch", "keras", "scikit-learn", "opencv", "hugging face",
    "aws", "azure", "gcp", "firebase", "heroku",
    "mysql", "postgresql", "mongodb", "redis", "elasticsearch", "sqlite",
    "graphql", "rest api", "grpc", "kafka", "rabbitmq", "spark", "hadoop",
    "git", "linux", "figma", "tableau", "power bi", "excel",
]

LANG_TERMS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "c",
    "go", "golang", "rust", "sql", "r", "php", "ruby", "swift", "kotlin",
    "scala", "matlab", "perl", "dart", "html", "css", "bash", "shell",
]

# nicer display casing for terms that shouldn't just be Title Cased
DISPLAY_OVERRIDES = {
    "ai/ml": "AI/ML", "ai": "AI", "ml": "ML", "nlp": "NLP", "mlops": "MLOps",
    "ui/ux design": "UI/UX Design",
    "cnn": "CNN", "rnn": "RNN", "lstm": "LSTM", "gan": "GAN", "bert": "BERT",
    "gpt": "GPT", "llm": "LLM", "aws": "AWS", "gcp": "GCP", "sql": "SQL",
    "rest api": "REST API", "grpc": "gRPC", "graphql": "GraphQL",
    "next.js": "Next.js", "node.js": "Node.js", ".net": ".NET",
    "html": "HTML", "css": "CSS", "php": "PHP", "c++": "C++", "c#": "C#",
    "c": "C", "r": "R", "go": "Go", "golang": "Go",
    "github actions": "GitHub Actions", "opencv": "OpenCV",
    "hugging face": "Hugging Face", "power bi": "Power BI",
    "fastapi": "FastAPI", "pytorch": "PyTorch", "tensorflow": "TensorFlow",
    "javascript": "JavaScript", "typescript": "TypeScript", "mysql": "MySQL",
    "postgresql": "PostgreSQL", "mongodb": "MongoDB", "scikit-learn": "scikit-learn",
    "matlab": "MATLAB", "ui/ux": "UI/UX",
}


def _display(term: str) -> str:
    return DISPLAY_OVERRIDES.get(term, term.title())


@lru_cache(maxsize=1)
def _get_nlp():
    """Load a spaCy tokenizer once and cache it.

    Phrase matching only needs tokenization, so a blank English pipeline is
    enough when the small English model has not been downloaded.
    """
    try:
        return spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    except OSError:
        return spacy.blank("en")


@lru_cache(maxsize=1)
def _get_matcher():
    nlp = _get_nlp()
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("SKILL", [nlp.make_doc(t) for t in SKILL_TERMS])
    matcher.add("TECHNOLOGY", [nlp.make_doc(t) for t in TECH_TERMS])
    matcher.add("LANGUAGE", [nlp.make_doc(t) for t in LANG_TERMS])
    return matcher


def _filter_overlaps(spans):
    """Given (start, end, label, text) tuples, drop shorter spans that are
    fully contained inside a longer one (so 'ai' doesn't also fire next to
    'ai/ml' when both match the same stretch of text)."""
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    kept = []
    occupied = set()
    for start, end, label, text in spans:
        token_range = set(range(start, end))
        if token_range & occupied:
            continue
        occupied |= token_range
        kept.append((start, end, label, text))
    return kept


def extract(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {"skill": [], "technology": [], "language": [], "raw_text": text}

    nlp = _get_nlp()
    matcher = _get_matcher()
    doc: Doc = nlp(text)

    raw_spans = []
    for match_id, start, end in matcher(doc):
        label = nlp.vocab.strings[match_id]
        raw_spans.append((start, end, label, doc[start:end].text.lower()))

    kept = _filter_overlaps(raw_spans)

    buckets = {"SKILL": set(), "TECHNOLOGY": set(), "LANGUAGE": set()}
    for _, _, label, term in kept:
        buckets[label].add(term)

    # A bare "ai" or "ml" already implies the "AI/ML" skill area if nothing
    # more specific was mentioned — small quality-of-life normalization.
    if ("ai" in buckets["SKILL"] or "ml" in buckets["SKILL"]) and "ai/ml" not in buckets["SKILL"]:
        buckets["SKILL"].discard("ai")
        buckets["SKILL"].discard("ml")
        buckets["SKILL"].add("ai/ml")

    return {
        "skill": sorted(_display(t) for t in buckets["SKILL"]),
        "technology": sorted(_display(t) for t in buckets["TECHNOLOGY"]),
        "language": sorted(_display(t) for t in buckets["LANGUAGE"]),
        "raw_text": text,
    }
