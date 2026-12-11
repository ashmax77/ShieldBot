"""Hugging Face Spaces entrypoint for ShieldBot.

Spaces (Gradio SDK) imports this module and serves the ``demo`` Blocks app.
Locally you can also run: ``python app.py`` or ``uv run shieldbot chat``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# ZeroGPU Spaces require at least one @spaces.GPU function. ShieldBot's
# chat path uses OpenAI + CPU MiniLM rerank, so keep real work outside GPU.
try:
    import spaces

    @spaces.GPU(duration=1)
    def _zerogpu_keepalive() -> None:
        """Satisfy ZeroGPU hosting; inference stays on OpenAI + CPU."""
        return None

except ImportError:  # local / non-ZeroGPU runtimes
    pass

from shieldbot.chat_app import build_app  # noqa: E402
from shieldbot.retrieve import load_index  # noqa: E402

try:
    load_index()
    print("ShieldBot index loaded.")
except FileNotFoundError as error:
    print(
        f"Warning: {error}\n"
        "Upload or build a Chroma index under vector_db/ and ensure the "
        "knowledge base is available before chatting."
    )

demo = build_app()
demo.queue(default_concurrency_limit=5)

if __name__ == "__main__":
    demo.launch()
