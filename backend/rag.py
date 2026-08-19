"""
Part 3 - RAG Recruiter
- Understands resumes & job descriptions in depth (chunked + embedded)
- Answers questions about candidate-job fit
- Provides reasoning behind recommendations
- Stretch: improved retrieval accuracy via hybrid search (embeddings + BM25),
  conversation memory, and multilingual replies.
"""
import re
import uuid
import math
from typing import List, Dict, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from rank_bm25 import BM25Okapi

from . import ai, config

RAG_SYSTEM = """You are an experienced technical recruiter's assistant.
Answer the user's question using ONLY the context passages provided below.
If the context does not contain enough information, say so honestly instead of guessing.
Always explain your reasoning (why a candidate fits or doesn't fit, citing specific
skills/experience from the context) rather than giving a bare yes/no.
Reply in the same language the user's question was written in.
"""


def _chunk_text(
    text: str,
    chunk_size: int = config.RAG_CHUNK_SIZE,
    overlap: int = config.RAG_CHUNK_OVERLAP,
) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9+#.]+", text.lower())


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class VectorStore:
    """A tiny in-memory hybrid (BM25 + embedding) vector store — no external DB required."""

    def __init__(self):
        self.docs: List[Dict] = []  # {id, document, embedding, metadata}
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []

    def add_document(self, doc_id: str, text: str, metadata: dict) -> None:
        for i, chunk in enumerate(_chunk_text(text)):
            try:
                emb = ai.embed(chunk)
            except ai.OllamaError:
                emb = []
            doc = Document(page_content=chunk, metadata={**metadata, "parent_id": doc_id})
            self.docs.append({
                "id": f"{doc_id}::chunk{i}",
                "document": doc,
                "text": doc.page_content,
                "embedding": emb,
                "metadata": doc.metadata,
            })
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        self._tokenized_corpus = [_tokenize(d["text"]) for d in self.docs]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def remove_by_parent(self, doc_id: str) -> None:
        self.docs = [d for d in self.docs if d["metadata"].get("parent_id") != doc_id]
        self._rebuild_bm25()

    def search(self, query: str, top_k: int = config.RAG_TOP_K,
               filter_types: Optional[List[str]] = None) -> List[Dict]:
        if not self.docs:
            return []

        candidates = self.docs
        if filter_types:
            candidates = [d for d in self.docs if d["metadata"].get("type") in filter_types]
        if not candidates:
            return []

        # --- semantic score ---
        try:
            q_emb = ai.embed(query)
        except ai.OllamaError:
            q_emb = []
        sem_scores = [_cosine(q_emb, d["embedding"]) for d in candidates]

        # --- keyword (BM25) score, normalized 0-1 ---
        tokenized_query = _tokenize(query)
        idxs = [self.docs.index(d) for d in candidates]
        if self._bm25:
            raw_bm25 = [self._bm25.get_scores(tokenized_query)[i] for i in idxs]
            max_bm25 = max(raw_bm25) if raw_bm25 and max(raw_bm25) > 0 else 1.0
            bm25_scores = [s / max_bm25 for s in raw_bm25]
        else:
            bm25_scores = [0.0] * len(candidates)

        # --- hybrid fusion (weighted) ---
        combined = [
            (config.RAG_SEMANTIC_WEIGHT * sem + config.RAG_KEYWORD_WEIGHT * kw, d)
            for sem, kw, d in zip(sem_scores, bm25_scores, candidates)
        ]
        combined.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in combined[:top_k]]


# a single process-wide store is fine for a demo/project
store = VectorStore()

_rag_prompt = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "Context passages:\n{context}\n\n"
        "Question: {question}",
    ),
])
_rag_chain = _rag_prompt | ai.get_chat_model(temperature=0.3) | StrOutputParser()
_rag_chain_with_history = RunnableWithMessageHistory(
    _rag_chain,
    ai.get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)


def index_document(text: str, doc_type: str, title: str, doc_id: Optional[str] = None) -> str:
    """doc_type: 'resume' or 'job'"""
    doc_id = doc_id or str(uuid.uuid4())
    store.add_document(doc_id, text, {"type": doc_type, "title": title})
    return doc_id


def answer_question(session_id: str, question: str, resume_id: Optional[str] = None,
                     job_id: Optional[str] = None) -> dict:
    filter_types = None
    hits = store.search(question, filter_types=filter_types)

    # If the user pinned a specific resume/job, make sure those chunks are represented
    pinned = []
    if resume_id:
        pinned += [d for d in store.docs if d["metadata"].get("parent_id") == resume_id]
    if job_id:
        pinned += [d for d in store.docs if d["metadata"].get("parent_id") == job_id]

    combined_hits = {d["id"]: d for d in (hits + pinned)}.values()
    context_blocks = []
    sources = []
    for d in combined_hits:
        label = f"[{d['metadata'].get('type', 'doc').upper()}: {d['metadata'].get('title', 'untitled')}]"
        context_blocks.append(f"{label}\n{d['text']}")
        sources.append(d['metadata'].get('title', 'untitled'))

    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no matching documents indexed yet)"

    try:
        answer = _rag_chain_with_history.invoke(
            {"context": context, "question": question},
            config={"configurable": {"session_id": session_id}},
        )
    except ai.OllamaError as e:
        answer = f"I couldn't reach the local LLM ({e}). Please check that `ollama serve` is running."
        ai.append_turn(session_id, question, answer)
    except Exception as e:
        answer = f"I couldn't reach the local LLM ({e}). Please check that `ollama serve` is running."
        ai.append_turn(session_id, question, answer)

    return {"answer": answer, "sources": sorted(set(sources))}
