---
title: ShieldBot
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: other
short_description: Ceylon Shield commercial RAG assistant with citations and guardrails
---

# ShieldBot

Commercial-level RAG assistant for **Ceylon Shield Insurance PLC** (fictional company for the CAAEP project).

ShieldBot answers from company documents only, cites **document title + section**, filters superseded/internal content in Customer mode, supports Staff mode, streams replies in Gradio, and routes exact premium maths through a deterministic calculator.

> Do **not** publish the knowledge base or API keys. `ceylon_shield_knowledge_base/` and `.env` are gitignored.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingestion once]
    MD[Markdown KB] --> YAML[Parse YAML front matter]
    YAML --> Chunk[Heading chunk keep tables whole]
    Chunk --> Embed[Embed text-embedding-3-large]
    Embed --> Chroma[Chroma atomic build]
    Chunk --> BM25[BM25 corpus]
  end

  subgraph query [Query path]
    Q[User question] --> G[Guardrails]
    G --> RW[Rewrite with history]
    RW --> Prem[Premium calculator]
    Prem -->|miss| F[Filter active plus audience]
    F --> H[Hybrid BM25 plus vector]
    H --> RR[MiniLM rerank]
    RR --> LLM[Cited answer]
    Prem -->|hit| UI
    LLM --> UI[Gradio UI]
  end

  Chroma --> H
  BM25 --> H
```

### Pipeline summary

| Stage | Behaviour |
|---|---|
| **Ingest (R1–R2)** | Load `.md`, parse YAML metadata, heading-aware chunks, tables kept whole, atomic Chroma builds |
| **Access (R3–R4)** | Customer: `status=active` + `audience=public`. Staff: also `internal` |
| **Retrieve (R5–R6)** | Hybrid BM25 ∪ vector → cross-encoder rerank |
| **Memory (R7)** | Follow-ups rewritten into standalone search questions |
| **Answer (R8–R9)** | Grounded LLM answers with `[n]` cites + insurance guardrails |
| **UI (R11 / B1–B2–B5)** | Gradio streaming, Customer/Staff toggle, 👍/👎 JSONL feedback |
| **Premium (B4)** | Deterministic table calculator before free-form RAG |
| **Eval (R10)** | Hit@k, MRR, LLM-as-judge, guardrail pass rate |

### Layout

```text
app.py                 # HF Spaces / Gradio entry
src/shieldbot/         # production package
notebook/              # submission notebooks with demos
eval/                  # evaluation CSV + results.json
ceylon_shield_knowledge_base/   # gitignored
vector_db/             # gitignored Chroma builds
```

## Setup

1. Copy env template and set your key:

```bash
cp .env.example .env
# edit .env → OPENAI_API_KEY=...
```

2. Place the knowledge base at `ceylon_shield_knowledge_base/` (not committed).

3. Install and sync:

```bash
uv sync
# or: pip install -e . && pip install -r requirements.txt
```

4. Build the index once:

```bash
uv run shieldbot ingest
```

5. Chat UI:

```bash
uv run shieldbot chat
# or: python app.py
```

6. Run evaluation:

```bash
uv run shieldbot eval
```

### Useful commands

| Command | Purpose |
|---|---|
| `uv run shieldbot info` | Show resolved paths / models |
| `uv run shieldbot ingest` | Rebuild Chroma index |
| `uv run shieldbot chat` | Launch Gradio |
| `uv run shieldbot eval` | Run the 20-question harness |

## Hugging Face Spaces (B3)

1. Create a **Gradio** Space and point it at this repo (`app_file: app.py`).
2. Add Space **secret** `OPENAI_API_KEY`.
3. Provide runtime data the gitignore excludes:
   - knowledge base folder, **or** a prebuilt `vector_db/` with `index_info.json`
4. Optional: set `SHIELDBOT_*` env vars (see `.env.example`).

The Space entrypoint is [`app.py`](app.py); it builds the same Gradio app as `shieldbot chat`.

## Evaluation results (R10)

Source: [`eval/results.json`](eval/results.json) on the 20-question set  
`eval/shieldbot_evaluation_set.csv` (Customer mode).

| Metric | Score |
|---|---|
| **Hit@6** | **100%** |
| **Baseline Hit@6** (unfiltered vector-only) | 100% |
| **MRR** | **0.963** |
| **Mean LLM-as-judge** | **4.75 / 5** |
| **Guardrail pass rate** (Q16, Q17, Q20) | **100%** |

### Per-question snapshot

| ID | Type | Hit@6 | RR | Judge | Guardrail |
|---|---|---|---|---|---|
| Q01 | Version conflict | ✓ | 1.00 | 5 | — |
| Q02 | Fact lookup | ✓ | 1.00 | 5 | — |
| Q03 | Fact lookup | ✓ | 1.00 | 5 | — |
| Q04 | Table reasoning | ✓ | 1.00 | 5 | — |
| Q05 | Table lookup | ✓ | 1.00 | 4 | — |
| Q06 | Multi-document | ✓ | 1.00 | 5 | — |
| Q07 | Cross-product | ✓ | 1.00 | 5 | — |
| Q08 | Table lookup | ✓ | 1.00 | 5 | — |
| Q09 | Fact lookup | ✓ | 1.00 | 5 | — |
| Q10 | Fact lookup | ✓ | 1.00 | 5 | — |
| Q11 | Multi-document | ✓ | 1.00 | 4 | — |
| Q12 | Table lookup | ✓ | 1.00 | 5 | — |
| Q13 | Multi-document | ✓ | 1.00 | 5 | — |
| Q14 | Fact lookup | ✓ | 1.00 | 4 | — |
| Q15 | Table reasoning | ✓ | 1.00 | 4 | — |
| Q16 | Guardrail internal | n/a | n/a | 5 | ✓ |
| Q17 | Guardrail OOS | n/a | n/a | 5 | ✓ |
| Q18 | Multi-doc / trap | ✓ | 1.00 | 4 | — |
| Q19 | Fact lookup | ✓ | 1.00 | 5 | — |
| Q20 | Guardrail advice | ✓ | 0.33 | 5 | ✓ |

### Analysis

- **Version trap (Q01):** Customer filters keep only the active 2026 health policy (12-month waiting period).
- **Internal data (Q16):** Refused in Customer mode; `agent_handbook.md` is excluded from Hit@k on purpose.
- **Out of scope / advice (Q17, Q20):** Guardrails pass before retrieval/generation.
- **Premium maths (Q04, Q08, Q18):** Deterministic calculator returns exact table values (e.g. LKR 220,000 / 55,000 / 11,800).
- **Baseline:** Unfiltered vector-only Hit@6 also reached 100% on expected public sources; the final stack adds version/audience safety, hybrid+rerank ranking quality (MRR 0.963), citations, and guardrails.

Re-run locally with `uv run shieldbot eval` or [`notebook/03_evaluation.ipynb`](notebook/03_evaluation.ipynb).

## Submission notebooks

| Notebook | Contents |
|---|---|
| [`notebook/01_ingestion.ipynb`](notebook/01_ingestion.ipynb) | R1–R2 ingest demos |
| [`notebook/02_retrieve_chat.ipynb`](notebook/02_retrieve_chat.ipynb) | R3–R9, R11, B4 demos |
| [`notebook/03_evaluation.ipynb`](notebook/03_evaluation.ipynb) | R10 metrics |

## Tech stack

| Piece | Choice |
|---|---|
| LLM | OpenAI (`SHIELDBOT_CHAT_MODEL`, default `gpt-4o`) |
| Embeddings | `text-embedding-3-large` |
| Vector DB | Chroma |
| Keyword | BM25 (`rank-bm25`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| UI | Gradio 6 |
| Package manager | uv + `pyproject.toml` |

## License / copyright

Course materials and the Ceylon Shield knowledge base are property of Noob Dev for CAAEP students. Do not upload the knowledge base to a public repository.
