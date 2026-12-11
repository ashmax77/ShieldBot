# ShieldBot

Commercial-level RAG assistant for **Ceylon Shield Insurance PLC**.

## Quick start

1. Copy `.env.example` → `.env` and set your `OPENAI_API_KEY`.
2. Install deps (example with uv):

```bash
uv sync
```

3. Check resolved config:

```bash
uv run shieldbot info
```

Knowledge base path defaults to `ceylon_shield_knowledge_base/` (gitignored).  
Submission notebooks will live under `notebook/`. Production code lives under `src/shieldbot/`.

Full architecture, evaluation results, and setup details will be filled in as features land.
