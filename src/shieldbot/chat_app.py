"""Gradio chat application (R11, B1 streaming toggle, B2 stream, B5 feedback)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr

from shieldbot import config
from shieldbot.answer import answer_question
from shieldbot.retrieve import MODE_CUSTOMER, MODE_STAFF, load_index, normalize_mode
from shieldbot.rewrite import message_text

# Last completed turn — used so 👍/👎 can log question + answer + sources together
_last_turn: dict[str, Any] = {
    "question": "",
    "answer": "",
    "mode": MODE_CUSTOMER,
    "history": [],
}


def _history_to_dicts(history: list[Any] | None) -> list[dict[str, Any]]:
    """Normalize Gradio chat history into ``{role, content}`` dicts."""
    if not history:
        return []

    messages: list[dict[str, Any]] = []
    for item in history:
        if isinstance(item, dict):
            role = str(item.get("role", "")).lower()
            content = message_text(item.get("content", ""))
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
            continue

        # Older tuples: (user, assistant)
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            user_text = message_text(item[0])
            assistant_text = message_text(item[1])
            if user_text:
                messages.append({"role": "user", "content": user_text})
            if assistant_text:
                messages.append({"role": "assistant", "content": assistant_text})
    return messages


def _extract_sources(answer: str) -> str:
    marker = "**Sources:**"
    if marker in answer:
        return answer.split(marker, 1)[1].strip()
    return ""


def log_feedback(
    *,
    question: str,
    answer: str,
    rating: str,
    mode: str,
    history: list[dict[str, Any]] | None = None,
) -> None:
    """Append one feedback record to the JSONL log (B5)."""
    path: Path = config.FEEDBACK_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rating": rating,
        "mode": normalize_mode(mode),
        "question": question,
        "answer": answer,
        "sources": _extract_sources(answer),
        "history": history or [],
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def chat(question: str, history: list[Any], mode: str):
    """Gradio chat handler: streams the ShieldBot answer for the selected mode."""
    resolved_mode = normalize_mode(mode)
    hist = _history_to_dicts(history)
    final_answer = ""

    try:
        load_index()
        for partial in answer_question(question, hist, mode=resolved_mode):
            final_answer = partial
            yield partial
    except Exception as error:  # noqa: BLE001 - show a friendly UI message
        print("Chat error:", repr(error))
        final_answer = (
            "Sorry, I am having trouble right now. Please try again in a minute. "
            f"If this continues, call {config.HOTLINE}."
        )
        yield final_answer
    finally:
        _last_turn["question"] = question
        _last_turn["answer"] = final_answer
        _last_turn["mode"] = resolved_mode
        _last_turn["history"] = hist


def _on_like(data: gr.LikeData, mode: str) -> None:
    """Persist 👍 / 👎 feedback for the latest assistant message."""
    raw = data.value
    if isinstance(raw, dict):
        answer = message_text(raw.get("value", raw.get("content", "")))
    else:
        answer = message_text(raw)

    if not answer:
        answer = str(_last_turn.get("answer") or "")

    rating = "up" if data.liked else "down"
    log_feedback(
        question=str(_last_turn.get("question") or ""),
        answer=answer,
        rating=rating,
        mode=mode or str(_last_turn.get("mode") or MODE_CUSTOMER),
        history=list(_last_turn.get("history") or []),
    )
    print(f"Logged feedback ({rating}) → {config.FEEDBACK_LOG}")


def build_app() -> gr.Blocks:
    """Create the Gradio Blocks app (streaming + staff toggle + feedback)."""
    # Each example is [message, mode] because additional_inputs includes mode
    examples = [
        [
            "What is the waiting period for pre-existing conditions under Health Shield Plus?",
            MODE_CUSTOMER,
        ],
        ["Is the Batticaloa branch open on Saturday?", MODE_CUSTOMER],
        ["What is the weather in Colombo today?", MODE_CUSTOMER],
        ["What commission do agents earn on life policies?", MODE_CUSTOMER],
        ["What commission do agents earn on life policies?", MODE_STAFF],
    ]

    with gr.Blocks(title="ShieldBot") as demo:
        gr.Markdown(
            "# ShieldBot\n"
            "Ceylon Shield Insurance assistant — answers from company documents only, "
            "with citations. Switch to **Staff** mode to include internal docs."
        )
        mode = gr.Radio(
            choices=[MODE_CUSTOMER, MODE_STAFF],
            value=MODE_CUSTOMER,
            label="Access mode",
            info="Customer = public active docs only. Staff = also internal docs.",
        )

        chatbot = gr.Chatbot(
            label="ShieldBot",
            height=480,
            buttons=["copy"],
            feedback_options=("Like", "Dislike"),
        )
        chatbot.like(_on_like, inputs=[mode], outputs=None)

        gr.ChatInterface(
            fn=chat,
            chatbot=chatbot,
            additional_inputs=[mode],
            title=None,
            description=(
                "Ask about policies, premiums, claims, branches, and service procedures. "
                "Use 👍 / 👎 on answers to log feedback."
            ),
            examples=examples,
            flagging_mode="manual",
            flagging_options=("Like", "Dislike"),
            flagging_dir=str(config.PROJECT_ROOT / "logs" / "gradio_flagged"),
            fill_height=False,
        )

    return demo


def launch_app(
    *,
    share: bool = False,
    server_name: str | None = None,
    server_port: int | None = None,
) -> None:
    """Load the index (if present) and launch the Gradio UI."""
    try:
        load_index()
        print(f"Index ready: {config.INDEX_INFO_PATH}")
    except FileNotFoundError as error:
        print(f"Warning: {error}")

    app = build_app()
    app.queue(default_concurrency_limit=5)
    app.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
    )


if __name__ == "__main__":
    launch_app()
