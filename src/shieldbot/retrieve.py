"""Index loading, access control (R3–R4), hybrid retrieval + rerank (R5–R6).

Status/audience are stored at ingest time; this module enforces them at query time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi

from shieldbot import config

Mode = Literal["customer", "staff"]

MODE_CUSTOMER: Mode = "customer"
MODE_STAFF: Mode = "staff"

_current: dict[str, Any] = {"index_path": None}
_reranker: Any = None


def normalize_mode(mode: str | None) -> Mode:
    """Map UI / CLI labels onto customer | staff. Unknown → customer."""
    if mode is None:
        return MODE_CUSTOMER
    value = mode.strip().lower()
    if value in {"staff", "agent", "internal", "employee"}:
        return MODE_STAFF
    return MODE_CUSTOMER


def build_metadata_filter(
    mode: str | Mode = MODE_CUSTOMER,
    *,
    include_superseded: bool = False,
) -> dict[str, Any]:
    """Chroma ``where`` filter for version + audience control.

    - Customer (default): ``status=active`` AND ``audience=public``
    - Staff: ``status=active`` AND ``audience in {public, internal}``
    - ``include_superseded`` is off by default (R3); only for deliberate audits
    """
    resolved = normalize_mode(mode)
    status_clause: dict[str, Any]
    if include_superseded:
        status_clause = {"status": {"$in": ["active", "superseded"]}}
    else:
        status_clause = {"status": {"$eq": "active"}}

    if resolved == MODE_STAFF:
        audience_clause: dict[str, Any] = {
            "audience": {"$in": ["public", "internal"]}
        }
    else:
        audience_clause = {"audience": {"$eq": "public"}}

    return {"$and": [status_clause, audience_clause]}


def is_chunk_allowed(
    metadata: dict[str, Any],
    mode: str | Mode = MODE_CUSTOMER,
    *,
    include_superseded: bool = False,
) -> bool:
    """Python-side check mirroring ``build_metadata_filter`` (for BM25)."""
    resolved = normalize_mode(mode)
    status = str(metadata.get("status", "active")).lower()
    audience = str(metadata.get("audience", "public")).lower()

    if not include_superseded and status != "active":
        return False
    if include_superseded and status not in {"active", "superseded"}:
        return False

    if resolved == MODE_STAFF:
        return audience in {"public", "internal"}
    return audience == "public"


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens for BM25."""
    return re.findall(r"\w+", text.lower())


def _resolve_index_path(raw: str) -> str:
    """Resolve ``index_info.json`` paths across machines (local Windows → HF Spaces).

    Prefer the stored path when it exists; otherwise treat the final path
    component as a build folder under ``config.INDEX_FOLDER``.
    """
    candidate = Path(raw)
    if candidate.exists():
        return str(candidate)

    build_name = candidate.name
    local = config.INDEX_FOLDER / build_name
    if local.exists():
        return str(local)

    raise FileNotFoundError(
        f"Chroma build not found at {raw!r} or {local}. "
        "Upload vector_db/ or run ingestion."
    )


def load_index(*, force: bool = False) -> dict[str, Any]:
    """Open the active Chroma build from ``index_info.json`` (hot-swappable)."""
    global _current

    if not config.INDEX_INFO_PATH.exists():
        raise FileNotFoundError(
            f"No database found at {config.INDEX_INFO_PATH}. Run ingestion first."
        )

    info = json.loads(config.INDEX_INFO_PATH.read_text(encoding="utf-8"))
    index_path = _resolve_index_path(info["index_path"])

    if not force and _current.get("index_path") == index_path:
        return _current

    config.require_openai_api_key()
    vectorstore = Chroma(
        persist_directory=index_path,
        embedding_function=OpenAIEmbeddings(
            model=info["embedding_model"],
            api_key=config.require_openai_api_key(),
        ),
        collection_name=info["collection_name"],
    )

    data = vectorstore.get(include=["documents", "metadatas"])
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    chunks = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(documents, metadatas, strict=True)
    ]
    keyword_index = BM25Okapi([tokenize(chunk.page_content) for chunk in chunks])

    _current = {
        "index_path": index_path,
        "info": info,
        "vectorstore": vectorstore,
        "chunks": chunks,
        "keyword_index": keyword_index,
    }
    return _current


def get_index() -> dict[str, Any]:
    """Return the loaded index, opening it if needed.

    Uses the in-memory ``_current`` cache. Call ``load_index()`` explicitly
    when you want to pick up a newly switched Chroma build.
    """
    if _current.get("index_path") is None:
        return load_index()
    return _current


def get_reranker() -> Any:
    """Lazy-load the cross-encoder so import stays fast until first rerank.

    Always pin to CPU. On Hugging Face ZeroGPU, letting MiniLM auto-select
    CUDA triggers ``torch._C._cuda_init`` outside ``@spaces.GPU`` and breaks chat.
    """
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(config.RERANKER_MODEL, device="cpu")
    return _reranker


def vector_search(
    question: str,
    *,
    mode: str | Mode = MODE_CUSTOMER,
    k: int | None = None,
    include_superseded: bool = False,
) -> list[Document]:
    """Semantic search with R3/R4 metadata filters applied in Chroma."""
    index = get_index()
    k = k if k is not None else config.SEARCH_RESULTS
    where = build_metadata_filter(mode, include_superseded=include_superseded)
    return index["vectorstore"].similarity_search(
        question,
        k=k,
        filter=where,
    )


def keyword_search(
    question: str,
    *,
    mode: str | Mode = MODE_CUSTOMER,
    k: int | None = None,
    include_superseded: bool = False,
) -> list[Document]:
    """BM25 keyword search, filtered with the same audience/status rules."""
    index = get_index()
    k = k if k is not None else config.SEARCH_RESULTS
    scores = index["keyword_index"].get_scores(tokenize(question))
    ranked = sorted(
        zip(scores, index["chunks"], strict=True),
        key=lambda pair: pair[0],
        reverse=True,
    )

    results: list[Document] = []
    for score, chunk in ranked:
        if score <= 0:
            continue
        if not is_chunk_allowed(
            chunk.metadata, mode, include_superseded=include_superseded
        ):
            continue
        results.append(chunk)
        if len(results) >= k:
            break
    return results


def hybrid_search(
    question: str,
    *,
    mode: str | Mode = MODE_CUSTOMER,
    k: int | None = None,
    include_superseded: bool = False,
) -> list[Document]:
    """Union of vector + BM25 hits, deduped by ``page_content``."""
    unique: dict[str, Document] = {}
    for chunk in vector_search(
        question, mode=mode, k=k, include_superseded=include_superseded
    ) + keyword_search(
        question, mode=mode, k=k, include_superseded=include_superseded
    ):
        unique[chunk.page_content] = chunk
    return list(unique.values())


def rerank(
    question: str, chunks: list[Document]
) -> list[tuple[float, Document]]:
    """Score chunks with the MiniLM cross-encoder; best first."""
    if not chunks:
        return []

    scores = get_reranker().predict(
        [(question, chunk.page_content) for chunk in chunks]
    )
    ranked = sorted(
        zip(scores, chunks, strict=True),
        key=lambda pair: float(pair[0]),
        reverse=True,
    )
    return [(float(score), chunk) for score, chunk in ranked]


def find_best_chunks(
    question: str,
    *,
    mode: str | Mode = MODE_CUSTOMER,
    include_superseded: bool = False,
    search_k: int | None = None,
    best_k: int | None = None,
    min_score: float | None = None,
    refresh_index: bool = True,
) -> list[Document]:
    """Hybrid search → rerank → keep top relevant chunks (R5–R6)."""
    if refresh_index:
        load_index()

    best_k = best_k if best_k is not None else config.BEST_CHUNKS
    min_score = (
        min_score if min_score is not None else config.MIN_RELEVANCE_SCORE
    )

    ranked = rerank(
        question,
        hybrid_search(
            question,
            mode=mode,
            k=search_k,
            include_superseded=include_superseded,
        ),
    )

    best: list[Document] = []
    for score, chunk in ranked[:best_k]:
        if score >= min_score:
            best.append(chunk)
    return best
