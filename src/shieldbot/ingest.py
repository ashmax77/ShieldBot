"""Document ingestion: YAML metadata, structure-aware chunking, Chroma builds (R1–R2).

All documents are indexed, including ``status: superseded`` and ``audience: internal``.
Access control is enforced at retrieval time (R3–R4), not by dropping docs here.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from shieldbot import config

# Files that are not knowledge documents
_SKIP_NAMES = {"readme.md"}

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")

_METADATA_KEYS = (
    "doc_id",
    "title",
    "product",
    "doc_type",
    "version",
    "effective_date",
    "status",
    "audience",
    "supersedes",
    "confidentiality",
)


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split YAML front matter from the markdown body."""
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text.strip()

    raw_yaml, body = match.group(1), match.group(2)
    parsed = yaml.safe_load(raw_yaml) or {}
    if not isinstance(parsed, dict):
        raise ValueError("Front matter must be a YAML mapping")
    return parsed, body.strip()


def _chroma_safe(value: Any) -> str | int | float | bool | None:
    """Chroma only accepts str/int/float/bool metadata values."""
    if value is None:
        return None
    if isinstance(value, bool | int | float):
        return value
    return str(value)


def clean_body(text: str) -> str:
    """Remove decorative lines and collapse excess blank lines.

    Front matter is already stripped, so we do not delete remaining ``---``
    that might appear inside document content as thematic breaks with care:
    only underscore signature lines and 3+ blank lines are normalized.
    """
    text = re.sub(r"_{5,}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(folder: Path | None = None) -> tuple[list[Document], list[str]]:
    """Load every knowledge-base markdown file with YAML metadata attached."""
    root = folder or config.KNOWLEDGE_BASE
    if not root.is_dir():
        raise FileNotFoundError(f"Knowledge base not found: {root}")

    documents: list[Document] = []
    skipped: list[str] = []

    for path in sorted(root.rglob("*.md")):
        if path.name.lower() in _SKIP_NAMES:
            skipped.append(path.name)
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            skipped.append(path.name)
            continue

        try:
            front, body = parse_front_matter(text)
        except Exception:
            skipped.append(path.name)
            continue

        if not front:
            skipped.append(path.name)
            continue

        metadata: dict[str, Any] = {
            "source": path.name,
            "rel_path": str(path.relative_to(root)).replace("\\", "/"),
            "folder": path.parent.name,
        }
        for key in _METADATA_KEYS:
            if key in front:
                safe = _chroma_safe(front[key])
                if safe is not None:
                    metadata[key] = safe

        # Sensible fallbacks when YAML omits a field
        metadata.setdefault("title", path.stem)
        metadata.setdefault("doc_type", path.parent.name)
        metadata.setdefault("status", "active")
        metadata.setdefault("audience", "public")

        documents.append(
            Document(page_content=clean_body(body), metadata=metadata)
        )

    return documents, skipped


def _is_table_line(line: str) -> bool:
    return bool(_TABLE_LINE_RE.match(line))


def split_preserving_tables(
    text: str,
    size_splitter: RecursiveCharacterTextSplitter,
) -> list[str]:
    """Split text by size without cutting through markdown tables."""
    lines = text.splitlines(keepends=True)
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    mode: str | None = None

    def flush() -> None:
        nonlocal buf, mode
        if buf and mode:
            segments.append((mode, "".join(buf)))
        buf = []
        mode = None

    for line in lines:
        line_mode = "table" if _is_table_line(line) else "prose"
        # Blank lines inside a table block stay with the table
        if mode == "table" and line.strip() == "":
            # Peek: if next non-empty is still a table, keep blank in table
            buf.append(line)
            continue
        if mode is None:
            mode = line_mode
            buf.append(line)
            continue
        if line_mode == mode or (mode == "table" and line.strip() == ""):
            buf.append(line)
            continue
        # Leaving a table: strip trailing blank lines back to prose
        if mode == "table" and line_mode == "prose":
            trailing: list[str] = []
            while buf and buf[-1].strip() == "":
                trailing.insert(0, buf.pop())
            flush()
            mode = "prose"
            buf.extend(trailing)
            buf.append(line)
            continue
        flush()
        mode = line_mode
        buf.append(line)
    flush()

    parts: list[str] = []
    for kind, content in segments:
        content = content.strip()
        if not content:
            continue
        if kind == "table":
            # Requirement R2: tables stay whole, even if larger than chunk_size
            parts.append(content)
            continue
        pieces = size_splitter.split_text(content)
        parts.extend(piece.strip() for piece in pieces if piece.strip())
    return parts


def _section_heading(section_meta: dict[str, Any]) -> str:
    return (
        section_meta.get("h3")
        or section_meta.get("h2")
        or section_meta.get("h1")
        or ""
    )


def make_chunks(
    doc: Document,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_size: int | None = None,
) -> list[Document]:
    """Heading-aware chunks with whole tables and a context header on each chunk."""
    chunk_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    chunk_overlap = (
        chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP
    )
    min_chunk_size = (
        min_chunk_size if min_chunk_size is not None else config.MIN_CHUNK_SIZE
    )

    heading_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    sections = heading_splitter.split_text(doc.page_content)
    chunks: list[Document] = []

    title = str(doc.metadata.get("title", "Untitled"))
    product = str(doc.metadata.get("product", doc.metadata.get("folder", "")))

    for section in sections:
        heading = _section_heading(section.metadata)
        pieces = split_preserving_tables(section.page_content, size_splitter)

        for piece in pieces:
            if len(piece) < min_chunk_size:
                continue

            header = (
                f"Document: {product} - {title}\n"
                f"Section: {heading}\n\n"
            )
            chunks.append(
                Document(
                    page_content=header + piece,
                    metadata={**doc.metadata, "section": heading},
                )
            )

    return chunks


def build_chunks(folder: Path | None = None) -> tuple[list[Document], list[Document], list[str]]:
    """Load documents and expand them into retrieval chunks."""
    documents, skipped = load_documents(folder)
    chunks: list[Document] = []
    for doc in documents:
        chunks.extend(make_chunks(doc))
    return documents, chunks, skipped


def run_ingestion(folder: Path | None = None) -> dict[str, Any]:
    """Embed chunks into a new Chroma build and atomically switch ``index_info.json``."""
    config.require_openai_api_key()

    documents, chunks, skipped = build_chunks(folder)
    if not chunks:
        raise ValueError("No chunks produced — aborting ingestion.")

    index_folder = config.INDEX_FOLDER
    index_folder.mkdir(parents=True, exist_ok=True)

    build_name = datetime.now().strftime("build_%Y%m%d_%H%M%S")
    build_folder = index_folder / build_name

    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        api_key=config.require_openai_api_key(),
        max_retries=5,
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(build_folder),
        collection_name=config.COLLECTION_NAME,
    )

    saved_count = vectorstore._collection.count()
    if saved_count != len(chunks):
        shutil.rmtree(build_folder, ignore_errors=True)
        raise ValueError(
            f"Expected {len(chunks)} chunks but saved {saved_count}. "
            "Keeping the previous index."
        )

    builds = sorted(index_folder.glob("build_*"))
    to_remove = (
        builds[: -config.BUILDS_TO_KEEP] if config.BUILDS_TO_KEEP > 0 else builds
    )
    # Store the build folder name (portable across Windows → Linux / HF Spaces).
    # ``load_index`` resolves it under ``INDEX_FOLDER``.
    index_info = {
        "index_path": build_name,
        "embedding_model": config.EMBEDDING_MODEL,
        "collection_name": config.COLLECTION_NAME,
        "chunk_count": saved_count,
        "document_count": len(documents),
        "skipped": skipped,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "builds_removed": len(to_remove),
    }

    info_path = config.INDEX_INFO_PATH
    temporary = info_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(index_info, indent=2), encoding="utf-8")
    temporary.replace(info_path)

    for path in to_remove:
        shutil.rmtree(path, ignore_errors=True)

    return index_info
