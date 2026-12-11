"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root: .../ShieldBot (parents[0]=shieldbot, [1]=src, [2]=repo)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)


def _env(name: str, default: str | None = None) -> str:
    """Read an env var; treat missing/blank as unset so defaults still apply.

    python-dotenv loads empty ``KEY=`` entries as ``""``, which would bypass
    ``os.getenv(name, default)``. Fall back to ``default`` in that case.
    """
    value = os.getenv(name)
    if value is None or value.strip() == "":
        if default is None:
            raise ValueError(f"Missing required environment variable: {name}")
        return default
    return value


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

CHAT_MODEL = _env("SHIELDBOT_CHAT_MODEL", "gpt-4o")
EMBEDDING_MODEL = _env("SHIELDBOT_EMBEDDING_MODEL", "text-embedding-3-large")
RERANKER_MODEL = _env(
    "SHIELDBOT_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

KNOWLEDGE_BASE = _resolve_path(
    _env("SHIELDBOT_KNOWLEDGE_BASE", "ceylon_shield_knowledge_base")
)
INDEX_FOLDER = _resolve_path(_env("SHIELDBOT_INDEX_FOLDER", "vector_db"))
EVAL_CSV = _resolve_path(
    _env("SHIELDBOT_EVAL_CSV", "eval/shieldbot_evaluation_set.csv")
)
FEEDBACK_LOG = _resolve_path(
    _env("SHIELDBOT_FEEDBACK_LOG", "logs/feedback.jsonl")
)

CHUNK_SIZE = _env_int("SHIELDBOT_CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _env_int("SHIELDBOT_CHUNK_OVERLAP", 100)
MIN_CHUNK_SIZE = _env_int("SHIELDBOT_MIN_CHUNK_SIZE", 40)
SEARCH_RESULTS = _env_int("SHIELDBOT_SEARCH_RESULTS", 20)
BEST_CHUNKS = _env_int("SHIELDBOT_BEST_CHUNKS", 6)
MIN_RELEVANCE_SCORE = _env_float("SHIELDBOT_MIN_RELEVANCE_SCORE", -9.0)
MAX_HISTORY_MESSAGES = _env_int("SHIELDBOT_MAX_HISTORY_MESSAGES", 10)
MAX_QUESTION_LENGTH = _env_int("SHIELDBOT_MAX_QUESTION_LENGTH", 1000)
BUILDS_TO_KEEP = _env_int("SHIELDBOT_BUILDS_TO_KEEP", 2)

COLLECTION_NAME = _env("SHIELDBOT_COLLECTION_NAME", "shieldbot")
INDEX_INFO_PATH = INDEX_FOLDER / "index_info.json"

# Contact channels used by guardrails / handoff copy
HOTLINE = "0117 000 222"
CARE_EMAIL = "care@ceylonshield.lk"
CARE_PHONE = "0117 000 111"


def require_openai_api_key() -> str:
    """Fail fast when the API key is missing or still a placeholder."""
    key = (OPENAI_API_KEY or "").strip()
    if not key or "YOUR_API_KEY" in key or key == "sk-your-key-here":
        raise ValueError(
            "Set a real OPENAI_API_KEY in your .env file before running ShieldBot."
        )
    return key
