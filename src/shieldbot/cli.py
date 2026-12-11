"""Command-line entry points for ShieldBot."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shieldbot",
        description="Ceylon Shield commercial RAG assistant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Build / rebuild the vector index from the knowledge base")
    sub.add_parser("chat", help="Launch the Gradio chat UI")
    sub.add_parser("eval", help="Run the evaluation set and print metrics")
    sub.add_parser("info", help="Show resolved configuration paths and models")
    return parser


def cmd_info() -> int:
    from shieldbot import config

    print("ShieldBot configuration")
    print(f"  project_root     : {config.PROJECT_ROOT}")
    print(f"  knowledge_base  : {config.KNOWLEDGE_BASE}")
    print(f"  index_folder     : {config.INDEX_FOLDER}")
    print(f"  eval_csv         : {config.EVAL_CSV}")
    print(f"  feedback_log     : {config.FEEDBACK_LOG}")
    print(f"  chat_model       : {config.CHAT_MODEL}")
    print(f"  embedding_model  : {config.EMBEDDING_MODEL}")
    print(f"  reranker_model   : {config.RERANKER_MODEL}")
    print(f"  collection_name  : {config.COLLECTION_NAME}")
    key_ok = bool(config.OPENAI_API_KEY) and "YOUR_API_KEY" not in config.OPENAI_API_KEY
    print(f"  openai_api_key   : {'set' if key_ok else 'MISSING / placeholder'}")
    print(f"  kb_exists        : {config.KNOWLEDGE_BASE.is_dir()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return cmd_info()

    if args.command == "ingest":
        from shieldbot.ingest import run_ingestion

        run_ingestion()
        return 0

    if args.command == "chat":
        from shieldbot.chat_app import launch_app

        launch_app()
        return 0

    if args.command == "eval":
        from shieldbot.eval_runner import run_evaluation

        run_evaluation()
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
