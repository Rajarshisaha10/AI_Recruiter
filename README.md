km# Hire Desk - AI Recruitment Assistant

An AI recruitment assistant built with FastAPI, spaCy, LangChain, and local
Ollama models. It extracts skills from conversational text and resumes, matches
candidates to jobs, and runs a grounded RAG recruiter chat with per-session
LangChain chat history.

Everything runs locally by default. No cloud LLM API key is required.

## Features

| Area | What it does | Main files |
|---|---|---|
| Extraction | Converts text into `{skill, technology, language}` using deterministic spaCy phrase matching | `backend/extraction.py` |
| Matching | Extracts resume skills, suggests roles, scores resume-job fit, and explains the result | `backend/matching.py` |
| RAG Recruiter | Indexes resumes/jobs, retrieves context with hybrid search, and answers candidate-fit questions | `backend/rag.py` |
| AI Core | Uses `ChatOllama`, `OllamaEmbeddings`, LCEL helpers, output parsers, and chat history | `backend/ai.py` |
| Frontend | Browser UI for extraction, matching, chat, jobs, and voice input/output | `frontend/` |

## Tech Stack

- FastAPI and Uvicorn for the backend API.
- spaCy `PhraseMatcher` for deterministic skill extraction.
- LangChain, LangChain Core, LangChain Community, and LangChain Ollama.
- Ollama local models: `llama3.1` for chat and `nomic-embed-text` for embeddings.
- BM25 plus embedding cosine similarity for hybrid retrieval.

## Setup

Install and prepare Ollama:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
ollama serve
```

Create the Python environment and install dependencies:

Using `uv` (recommended):

```bash
uv sync
```

Or using standard `pip`:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run the app:

```bash
# With uv
uv run uvicorn backend.main:app --reload --port 8000

# Or with activated venv
uvicorn backend.main:app --reload --port 8000
```

Open `http://localhost:8000`.

## Configuration

All key runtime settings live in `backend/config.py` and can be overridden with
environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `CHAT_MODEL` | `llama3.1` | Chat model used by `ChatOllama` |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model used by `OllamaEmbeddings` |
| `MAX_MEMORY_TURNS` | `6` | Number of user/assistant turns kept per session |
| `RAG_TOP_K` | `5` | Retrieved chunks per RAG question |
| `RAG_CHUNK_SIZE` | `500` | Words per indexed chunk |
| `RAG_CHUNK_OVERLAP` | `80` | Overlap between chunks |

## API Endpoints

- `GET /health` - backend health check.
- `POST /api/extract` - extract skills, technologies, and languages.
- `POST /api/resume/upload` - upload PDF/DOCX/TXT resume and index it.
- `POST /api/jobs` and `GET /api/jobs` - create/list job postings.
- `POST /api/match` - score a resume against a job description or job ID.
- `POST /api/rag/chat` - ask the RAG recruiter a multi-turn question.
- `POST /api/rag/clear-memory` - clear one chat session's LangChain history.
- `GET /api/rag/index-status` - count indexed chunks.

## Architecture

`backend/ai.py` is the single LangChain infrastructure layer. It builds
`ChatOllama` and `OllamaEmbeddings`, exposes small LCEL helper functions, and
owns the per-session `InMemoryChatMessageHistory` store. `backend/matching.py`
uses `ChatPromptTemplate`, `JsonOutputParser`, and `StrOutputParser` for role
suggestion and fit reasoning.

`backend/rag.py` stores indexed chunks as LangChain `Document` objects. Search
combines semantic similarity from Ollama embeddings with BM25 keyword scores,
then passes the retrieved context into a LangChain prompt containing
`MessagesPlaceholder(variable_name="history")`.

The RAG chain is wrapped with `RunnableWithMessageHistory`, so each chat
request automatically receives prior messages and records the latest
user/assistant turn.

`backend/resume_parser.py` loads resumes (PDF, DOCX, TXT) directly into LangChain `Document` objects (`langchain_core.documents.Document`), extracting per-page or combined content along with structured metadata.

Simplified backend map:

```text
backend/config.py          settings
backend/ai.py              LangChain models, embeddings, parsers, memory
backend/extraction.py      spaCy skill extraction
backend/matching.py        resume-job scoring and reasoning
backend/rag.py             document indexing, retrieval, chat chain
backend/main.py            FastAPI routes
backend/resume_parser.py   LangChain Document text loading (PDF/DOCX/TXT)
backend/schemas.py         request/response models
```

## Graceful Fallbacks

Extraction never needs Ollama. Matching and RAG try LangChain/Ollama first, then
return clear offline fallback messages or heuristic scores if Ollama is not
running. This keeps demos stable even when the local model server has not been
started yet.

## Seed Sample Jobs

With the backend running:

```bash
python seed_jobs.py
```

This loads `data/sample_jobs.json` into the in-memory job board and RAG index.

## Presentation Guide

See `explanation.txt` for a viva-friendly walkthrough of the architecture,
LangChain migration, chat history, algorithms, file-by-file responsibilities,
and Q&A preparation.
