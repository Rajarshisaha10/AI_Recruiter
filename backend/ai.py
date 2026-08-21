import json
from typing import Dict, List, Optional

import requests
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from . import config


class OllamaError(RuntimeError):
    pass


_SESSIONS: Dict[str, InMemoryChatMessageHistory] = {}


def get_chat_model(model: Optional[str] = None, temperature: Optional[float] = None) -> ChatOllama:
    return ChatOllama(
        model=model or config.CHAT_MODEL,
        base_url=config.OLLAMA_HOST,
        temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
        timeout=config.LLM_TIMEOUT_SECONDS,
    )


def get_embedding_model(model: Optional[str] = None) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=model or config.EMBED_MODEL, base_url=config.OLLAMA_HOST)


def is_ollama_alive(timeout: float = 1.0) -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def invoke_chain(chain, payload: dict, fallback_message: Optional[str] = None):
    if not is_ollama_alive():
        raise OllamaError(
            f"Could not reach Ollama at {config.OLLAMA_HOST}. "
            f"Start Ollama and pull `{config.CHAT_MODEL}` / `{config.EMBED_MODEL}`."
        )
    try:
        return chain.invoke(payload)
    except Exception as e:
        message = fallback_message or (
            f"Could not reach Ollama at {config.OLLAMA_HOST}. "
            f"Start Ollama and pull `{config.CHAT_MODEL}` / `{config.EMBED_MODEL}`."
        )
        raise OllamaError(message) from e


def make_prompt(system: str, human: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", system), ("human", human)])


def make_text_chain(system: str, human: str, temperature: float = 0.2):
    return make_prompt(system, human) | get_chat_model(temperature=temperature) | StrOutputParser()


def make_json_chain(system: str, human: str, temperature: float = 0.2):
    return make_prompt(system, human) | get_chat_model(temperature=temperature) | JsonOutputParser()


def embed(text: str, model: Optional[str] = None) -> List[float]:
    if not is_ollama_alive():
        return []
    embed_model = model or config.EMBED_MODEL
    try:
        return get_embedding_model(model=embed_model).embed_query(text)
    except Exception as e:
        legacy = _embed_with_legacy_ollama_endpoint(text, embed_model)
        if legacy:
            return legacy
        raise OllamaError(
            f"Could not reach Ollama embeddings at {config.OLLAMA_HOST}. "
            f"Did you `ollama pull {embed_model}`?"
        ) from e


def _embed_with_legacy_ollama_endpoint(text: str, model: str) -> List[float]:
    """Fallback for Ollama versions that expose /api/embeddings, not /api/embed."""
    try:
        response = requests.post(
            f"{config.OLLAMA_HOST}/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=60,
        )
        response.raise_for_status()
    except requests.RequestException:
        return []
    data = response.json()
    return data.get("embedding", [])


def safe_json_parse(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass
        return {}


def _prune(history: InMemoryChatMessageHistory) -> None:
    max_messages = config.MAX_MEMORY_TURNS * 2
    system_messages = [m for m in history.messages if isinstance(m, SystemMessage)]
    conversational = [m for m in history.messages if not isinstance(m, SystemMessage)]
    history.messages = system_messages[-1:] + conversational[-max_messages:]


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    history = _SESSIONS.setdefault(session_id, InMemoryChatMessageHistory())
    _prune(history)
    return history


def get_history(session_id: str) -> List[BaseMessage]:
    return list(get_session_history(session_id).messages)


def append_message(session_id: str, role: str, content: str) -> None:
    history = get_session_history(session_id)
    if role in {"assistant", "ai"}:
        history.add_message(AIMessage(content=content))
    elif role == "system":
        history.add_message(SystemMessage(content=content))
    else:
        history.add_message(HumanMessage(content=content))
    _prune(history)


def append_turn(session_id: str, human: str, ai: str) -> None:
    history = get_session_history(session_id)
    history.add_messages([HumanMessage(content=human), AIMessage(content=ai)])
    _prune(history)


def clear_history(session_id: str) -> None:
    _SESSIONS.pop(session_id, None)
