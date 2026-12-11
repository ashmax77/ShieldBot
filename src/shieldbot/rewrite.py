"""Query rewriting with conversation memory (R7)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from shieldbot import config

REWRITE_PROMPT = """
Rewrite the user's last question so that it makes sense on its own, using the chat history.
Replace vague words like "he", "she", "they", "their", "it", "that plan", "this one",
or "what about" with the concrete product, plan, branch, or topic from the conversation.
Keep Ceylon Shield insurance context (motor, health, life, home, travel, claims) when relevant.
If the question already makes sense on its own, return it unchanged.
Return only the rewritten question, nothing else.
""".strip()

_llm: ChatOpenAI | None = None


def get_chat_llm() -> ChatOpenAI:
    """Shared chat LLM used for rewrite (and later answer generation)."""
    global _llm
    if _llm is None:
        config.require_openai_api_key()
        _llm = ChatOpenAI(
            model=config.CHAT_MODEL,
            api_key=config.require_openai_api_key(),
            timeout=30,
            max_retries=2,
        )
    return _llm


def message_text(content: Any) -> str:
    """Extract text from a Gradio message (plain string or content blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if part is None:
                continue
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if text is not None:
                    parts.append(str(text))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts).strip()
    return str(content)


def llm_content_to_text(content: Any) -> str:
    """Normalize LLM message content; never turn ``None`` into the string ``\"None\"``."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return message_text(content)
    return str(content)


def history_to_messages(
    history: list[dict[str, Any]] | None,
    *,
    max_messages: int | None = None,
) -> list[BaseMessage]:
    """Turn Gradio-style chat history into LangChain messages."""
    if not history:
        return []

    limit = (
        max_messages
        if max_messages is not None
        else config.MAX_HISTORY_MESSAGES
    )
    messages: list[BaseMessage] = []
    for message in history[-limit:]:
        text = message_text(message.get("content", ""))
        if not text:
            continue
        role = str(message.get("role", "")).lower()
        if role in {"user", "human"}:
            messages.append(HumanMessage(content=text))
        elif role in {"assistant", "ai", "bot"}:
            messages.append(AIMessage(content=text))
    return messages


def rewrite_question(
    question: str,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """Turn a follow-up into a standalone search question using chat history."""
    question = (question or "").strip()
    if not question:
        return question
    if not history:
        return question

    messages: list[BaseMessage] = [
        SystemMessage(content=REWRITE_PROMPT),
        *history_to_messages(history),
        HumanMessage(content=question),
    ]
    rewritten = llm_content_to_text(get_chat_llm().invoke(messages).content)
    return rewritten.strip() or question
