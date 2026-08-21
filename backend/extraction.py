import re
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc

# -----------------------------------------------------------------------------
# Domain-based Skill Taxonomy & Synonyms
# Format: Canonical Display Name -> (Domain, Category [skill/technology/language], [aliases/variations])
# -----------------------------------------------------------------------------
TAXONOMY: Dict[str, Tuple[str, str, List[str]]] = {
    # --- AI / Machine Learning ---
    "AI/ML": ("AI / Machine Learning", "skill", ["ai/ml", "ai ml", "ai & ml", "ai and ml"]),
    "Artificial Intelligence": ("AI / Machine Learning", "skill", ["artificial intelligence", "ai"]),
    "Machine Learning": ("AI / Machine Learning", "skill", ["machine learning", "ml"]),
    "Deep Learning": ("AI / Machine Learning", "skill", ["deep learning", "dl"]),
    "Natural Language Processing": ("AI / Machine Learning", "skill", ["natural language processing", "nlp"]),
    "Computer Vision": ("AI / Machine Learning", "skill", ["computer vision", "cv"]),
    "Generative AI": ("AI / Machine Learning", "skill", ["generative ai", "genai", "gen ai"]),
    "LLM": ("AI / Machine Learning", "technology", ["llm", "llms", "large language models", "large language model"]),
    "RAG": ("AI / Machine Learning", "technology", ["rag", "retrieval augmented generation"]),
    "MLOps": ("AI / Machine Learning", "skill", ["mlops", "ml ops"]),
    "CNN": ("AI / Machine Learning", "technology", ["cnn", "cnns", "convolutional neural network", "convolutional neural networks"]),
    "RNN": ("AI / Machine Learning", "technology", ["rnn", "rnns", "recurrent neural network"]),
    "LSTM": ("AI / Machine Learning", "technology", ["lstm", "lstms"]),
    "GAN": ("AI / Machine Learning", "technology", ["gan", "gans", "generative adversarial network"]),
    "Transformer": ("AI / Machine Learning", "technology", ["transformer", "transformers", "transformer architecture"]),
    "BERT": ("AI / Machine Learning", "technology", ["bert"]),
    "GPT": ("AI / Machine Learning", "technology", ["gpt", "gpt-3", "gpt-4", "chatgpt"]),
    "PyTorch": ("AI / Machine Learning", "technology", ["pytorch", "torch"]),
    "TensorFlow": ("AI / Machine Learning", "technology", ["tensorflow", "tf"]),
    "Keras": ("AI / Machine Learning", "technology", ["keras"]),
    "Scikit-Learn": ("AI / Machine Learning", "technology", ["scikit-learn", "scikit learn", "sklearn"]),
    "Hugging Face": ("AI / Machine Learning", "technology", ["hugging face", "huggingface"]),
    "LangChain": ("AI / Machine Learning", "technology", ["langchain", "lang chain"]),
    "LlamaIndex": ("AI / Machine Learning", "technology", ["llamaindex", "llama-index", "llama index"]),
    "OpenCV": ("AI / Machine Learning", "technology", ["opencv", "open cv"]),
    "Ollama": ("AI / Machine Learning", "technology", ["ollama"]),

    # --- Web & Backend ---
    "FastAPI": ("Web & Backend", "technology", ["fastapi", "fast api", "fast-api"]),
    "Django": ("Web & Backend", "technology", ["django", "django rest framework", "drf"]),
    "Flask": ("Web & Backend", "technology", ["flask"]),
    "Node.js": ("Web & Backend", "technology", ["node.js", "nodejs", "node js", "node"]),
    "Express": ("Web & Backend", "technology", ["express", "express.js", "expressjs", "express js"]),
    "Spring Boot": ("Web & Backend", "technology", ["spring boot", "springboot", "spring-boot", "spring"]),
    ".NET": ("Web & Backend", "technology", [".net", "dotnet", "asp.net", "asp.net core", ".net core"]),
    "REST API": ("Web & Backend", "technology", ["rest api", "rest apis", "restful api", "restful apis", "rest", "restful"]),
    "GraphQL": ("Web & Backend", "technology", ["graphql", "graph ql"]),
    "gRPC": ("Web & Backend", "technology", ["grpc"]),
    "Web Development": ("Web & Backend", "skill", ["web development", "web dev"]),
    "Backend Development": ("Web & Backend", "skill", ["backend development", "backend", "back-end development", "back end"]),
    "Microservices": ("Web & Backend", "skill", ["microservices", "microservice architecture", "micro-services"]),

    # --- Frontend & Mobile ---
    "React": ("Frontend & Mobile", "technology", ["react", "react.js", "reactjs", "react js"]),
    "React Native": ("Frontend & Mobile", "technology", ["react native", "react-native"]),
    "Next.js": ("Frontend & Mobile", "technology", ["next.js", "nextjs", "next js", "next"]),
    "Vue": ("Frontend & Mobile", "technology", ["vue", "vue.js", "vuejs", "vue js"]),
    "Angular": ("Frontend & Mobile", "technology", ["angular", "angularjs", "angular.js", "angular js"]),
    "Frontend Development": ("Frontend & Mobile", "skill", ["frontend development", "frontend", "front-end development", "front end"]),
    "Full Stack Development": ("Frontend & Mobile", "skill", ["full stack development", "full stack", "fullstack development", "fullstack"]),
    "Mobile Development": ("Frontend & Mobile", "skill", ["mobile development", "mobile app development", "android development", "ios development"]),
    "UI/UX Design": ("Frontend & Mobile", "skill", ["ui/ux design", "ui/ux", "ui ux", "user interface design", "product design"]),
    "Figma": ("Frontend & Mobile", "technology", ["figma"]),
    "HTML": ("Frontend & Mobile", "technology", ["html", "html5"]),
    "CSS": ("Frontend & Mobile", "technology", ["css", "css3"]),
    "Tailwind CSS": ("Frontend & Mobile", "technology", ["tailwind css", "tailwind", "tailwindcss"]),

    # --- Cloud & DevOps ---
    "AWS": ("Cloud & DevOps", "technology", ["aws", "amazon web services", "amazon aws"]),
    "GCP": ("Cloud & DevOps", "technology", ["gcp", "google cloud", "google cloud platform"]),
    "Azure": ("Cloud & DevOps", "technology", ["azure", "microsoft azure"]),
    "Docker": ("Cloud & DevOps", "technology", ["docker", "containerization", "containers"]),
    "Kubernetes": ("Cloud & DevOps", "technology", ["kubernetes", "k8s"]),
    "CI/CD": ("Cloud & DevOps", "technology", ["ci/cd", "cicd", "continuous integration", "continuous deployment"]),
    "GitHub Actions": ("Cloud & DevOps", "technology", ["github actions", "gh actions"]),
    "Jenkins": ("Cloud & DevOps", "technology", ["jenkins"]),
    "Terraform": ("Cloud & DevOps", "technology", ["terraform"]),
    "Ansible": ("Cloud & DevOps", "technology", ["ansible"]),
    "Linux": ("Cloud & DevOps", "technology", ["linux", "unix", "ubuntu"]),
    "Cloud Computing": ("Cloud & DevOps", "skill", ["cloud computing", "cloud"]),
    "DevOps": ("Cloud & DevOps", "skill", ["devops", "dev ops"]),
    "Site Reliability Engineering": ("Cloud & DevOps", "skill", ["site reliability engineering", "sre"]),
    "Cybersecurity": ("Cloud & DevOps", "skill", ["cybersecurity", "cyber security", "information security"]),

    # --- Data & Databases ---
    "PostgreSQL": ("Data & Databases", "technology", ["postgresql", "postgres", "psql"]),
    "MySQL": ("Data & Databases", "technology", ["mysql"]),
    "MongoDB": ("Data & Databases", "technology", ["mongodb", "mongo"]),
    "Redis": ("Data & Databases", "technology", ["redis"]),
    "Elasticsearch": ("Data & Databases", "technology", ["elasticsearch", "elastic search"]),
    "SQLite": ("Data & Databases", "technology", ["sqlite", "sqlite3"]),
    "Kafka": ("Data & Databases", "technology", ["kafka", "apache kafka"]),
    "RabbitMQ": ("Data & Databases", "technology", ["rabbitmq", "rabbit mq"]),
    "Spark": ("Data & Databases", "technology", ["spark", "apache spark", "pyspark"]),
    "Hadoop": ("Data & Databases", "technology", ["hadoop", "apache hadoop"]),
    "Tableau": ("Data & Databases", "technology", ["tableau"]),
    "Power BI": ("Data & Databases", "technology", ["power bi", "powerbi"]),
    "Excel": ("Data & Databases", "technology", ["excel", "microsoft excel"]),
    "Data Science": ("Data & Databases", "skill", ["data science"]),
    "Data Engineering": ("Data & Databases", "skill", ["data engineering"]),
    "Data Analysis": ("Data & Databases", "skill", ["data analysis", "data analytics"]),
    "Database Administration": ("Data & Databases", "skill", ["database administration", "dba"]),

    # --- Programming Languages ---
    "Python": ("Programming Languages", "language", ["python", "python3"]),
    "JavaScript": ("Programming Languages", "language", ["javascript", "js"]),
    "TypeScript": ("Programming Languages", "language", ["typescript", "ts"]),
    "Java": ("Programming Languages", "language", ["java"]),
    "C++": ("Programming Languages", "language", ["c++", "cpp"]),
    "C#": ("Programming Languages", "language", ["c#", "csharp", "c sharp"]),
    "C": ("Programming Languages", "language", ["c"]),
    "Go": ("Programming Languages", "language", ["go", "golang", "go lang"]),
    "Rust": ("Programming Languages", "language", ["rust"]),
    "SQL": ("Programming Languages", "language", ["sql"]),
    "R": ("Programming Languages", "language", ["r", "r language", "r programming"]),
    "PHP": ("Programming Languages", "language", ["php"]),
    "Ruby": ("Programming Languages", "language", ["ruby", "ruby on rails", "rails"]),
    "Swift": ("Programming Languages", "language", ["swift"]),
    "Kotlin": ("Programming Languages", "language", ["kotlin"]),
    "Scala": ("Programming Languages", "language", ["scala"]),
    "Dart": ("Programming Languages", "language", ["dart"]),
    "Bash": ("Programming Languages", "language", ["bash", "shell", "shell scripting"]),
    "MATLAB": ("Programming Languages", "language", ["matlab"]),
}

# Build fast reverse lookup alias map -> Canonical Name
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canonical, (domain, cat, aliases) in TAXONOMY.items():
    _ALIAS_TO_CANONICAL[canonical.lower()] = canonical
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias.lower()] = canonical
        # Also map without spaces/hyphens (e.g. 'fastapi', 'fast api', 'fast-api')
        cleaned = re.sub(r"[\s\-_.]+", "", alias.lower())
        if cleaned:
            _ALIAS_TO_CANONICAL.setdefault(cleaned, canonical)


def normalize_skill(skill_name: str) -> str:
    """Normalize any skill string into its canonical display representation.
    Handles casing, hyphens, spaces, dots, and common synonyms.
    E.g. 'fastapi', 'FastAPI', 'fast api' -> 'FastAPI'
         'reactjs', 'React.js', 'react' -> 'React'
         'postgres', 'postgresql' -> 'PostgreSQL'
    """
    if not skill_name:
        return ""
    raw = skill_name.strip()
    lowered = raw.lower()

    # Exact alias match
    if lowered in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[lowered]

    # Cleaned (stripped punctuation/spaces) match
    cleaned = re.sub(r"[\s\-_.]+", "", lowered)
    if cleaned in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[cleaned]

    # Fallback to Title Case or original if capitalised
    return raw if any(c.isupper() for c in raw[1:]) else raw.title()


def get_skill_domain(skill_name: str) -> str:
    """Get the domain category for a skill."""
    canonical = normalize_skill(skill_name)
    if canonical in TAXONOMY:
        return TAXONOMY[canonical][0]
    return "Other Technical Skills"


def get_skill_category(skill_name: str) -> str:
    """Get legacy category ('skill', 'technology', 'language')."""
    canonical = normalize_skill(skill_name)
    if canonical in TAXONOMY:
        return TAXONOMY[canonical][1]
    return "technology"


@lru_cache(maxsize=1)
def _get_nlp():
    """Load a spaCy tokenizer once and cache it."""
    try:
        return spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    except OSError:
        return spacy.blank("en")


@lru_cache(maxsize=1)
def _get_matcher():
    """Build a spaCy PhraseMatcher covering all canonical skills and their alias variations."""
    nlp = _get_nlp()
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

    # Add all variations with their canonical name as key
    patterns_by_canonical: Dict[str, List[Doc]] = {}
    for canonical, (domain, cat, aliases) in TAXONOMY.items():
        all_forms = {canonical.lower()} | {a.lower() for a in aliases}
        patterns_by_canonical[canonical] = [nlp.make_doc(form) for form in all_forms if form]

    for canonical, docs in patterns_by_canonical.items():
        matcher.add(canonical, docs)

    return matcher


def _filter_overlaps(spans: List[Tuple[int, int, str, str]]) -> List[Tuple[int, int, str, str]]:
    """Given (start, end, label, text) tuples, drop shorter spans that are
    fully contained inside a longer one (e.g. avoid matching both 'ai' and 'ai/ml' on the same text)."""
    # Sort by start ascending, then length descending
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    kept = []
    occupied: Set[int] = set()
    for start, end, label, text in spans:
        token_range = set(range(start, end))
        if token_range & occupied:
            continue
        occupied |= token_range
        kept.append((start, end, label, text))
    return kept


def extract(text: str) -> dict:
    """Extract skills from text, normalize all variations (e.g. FastAPI / fastapi),
    and categorize by domain as well as legacy buckets (skill/technology/language).
    """
    text = (text or "").strip()
    if not text:
        return {
            "skill": [],
            "technology": [],
            "language": [],
            "raw_text": text,
        }

    nlp = _get_nlp()
    matcher = _get_matcher()
    doc: Doc = nlp(text)

    raw_spans = []
    for match_id, start, end in matcher(doc):
        canonical_label = nlp.vocab.strings[match_id]
        raw_spans.append((start, end, canonical_label, doc[start:end].text))

    kept = _filter_overlaps(raw_spans)

    found_canonicals: Set[str] = set()
    for _, _, canonical_label, _ in kept:
        found_canonicals.add(canonical_label)

    # Resolve AI/ML consolidation
    if ("Artificial Intelligence" in found_canonicals or "Machine Learning" in found_canonicals) and "AI/ML" not in found_canonicals:
        # Keep AI/ML if both or shorthand was used
        found_canonicals.add("AI/ML")

    # Group by domain
    by_domain: Dict[str, List[str]] = {}
    legacy_buckets: Dict[str, Set[str]] = {"skill": set(), "technology": set(), "language": set()}

    for canonical in found_canonicals:
        domain = get_skill_domain(canonical)
        cat = get_skill_category(canonical)

        by_domain.setdefault(domain, []).append(canonical)
        legacy_buckets[cat].add(canonical)

    # Sort items within each domain
    for domain in by_domain:
        by_domain[domain].sort()

    all_sorted = sorted(found_canonicals)

    return {
        "skill": sorted(legacy_buckets["skill"]),
        "technology": sorted(legacy_buckets["technology"]),
        "language": sorted(legacy_buckets["language"]),
        "raw_text": text,
    }
