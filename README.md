# Autonomous Agent & Self-Correcting RAG Engine

A cyclic multi-agent orchestration and RAG service built with **FastAPI**, **LangGraph**, **Qdrant**, and an OpenAI-compatible **vLLM** client, with deterministic fallbacks for offline local execution.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

- **Architecture & API Docs (GitHub Pages):** https://rishe17.github.io/autonomous_agent_rag_engine/

---

## Problem & Approach

Linear RAG chains fail as soon as a SQL query hits a schema mismatch or a vector lookup returns irrelevant context. This project replaces the linear pipeline with a cyclic state graph (`Planner -> Executor -> Evaluator -> Reflector -> Planner`, capped at `max_reflection_retries = 3`) so tool errors and zero-row queries trigger a diagnostic retry before final synthesis. Both LangGraph and Qdrant have zero-dependency in-memory fallbacks, and the LLM client falls back to deterministic responses when no vLLM/OpenAI-compatible server is running.

---

## System Architecture

```mermaid
flowchart TD
    User(["User Query"]) --> API["FastAPI Server (server/main.py)<br/>REST + SSE Stream"]
    API --> Planner["1. Planner Node<br/>(JSON thought, tool, tool_input)"]

    subgraph Loop["Cyclic Self-Correction Loop (max 3 retries)"]
        Planner --> Executor["2. Executor Node<br/>(TOOL_REGISTRY dispatch)"]
        Executor --> SQL["SQLite Tool"]
        Executor --> Qdrant["Qdrant Vector Store<br/>+ Hybrid Reranker"]
        Executor --> Sandbox["Python Sandbox Tool"]
        SQL --> Evaluator["3. Evaluator Node<br/>(Error / 0-row / grounded check)"]
        Qdrant --> Evaluator
        Sandbox --> Evaluator
        Evaluator -- "Failed & retries < 3" --> Reflector["4. Reflector Node<br/>(Increment retry + keep critique)"]
        Reflector --> Planner
    end

    Evaluator -- "Passed or max retries" --> Synthesizer["5. Synthesizer Node<br/>(LLMClient)"]
    Synthesizer --> Resp(["JSON / SSE Response"])
```

---

## Key Engineering Highlights

- **Cyclic State Graph (`agents/workflow.py`):** Implements `Planner`, `Executor`, `Evaluator`, `Reflector`, and `Synthesizer` nodes using LangGraph `StateGraph` (or a lightweight `FallbackStateGraph` when `langgraph` is unavailable).
- **Deterministic + LLM Guardrails:** Checks tool `status == "error"` and SQL `row_count == 0` deterministically before invoking the evaluator LLM, routing critiques back into the Planner prompt on retry (`max_reflection_retries = 3`).
- **Hybrid Retrieval Reranking (`rag/vector_store.py`):** Supports Qdrant (in-memory `:memory:` or remote URL) with `all-MiniLM-L6-v2` embeddings (384-d), plus a lexical overlap reranker computed as `0.7 * cosine_score + 0.3 * token_overlap`.
- **OpenAI-Compatible LLM Client (`llm/client.py`):** Connects to any OpenAI-compatible endpoint (default `http://localhost:8000/v1`, configurable via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL_NAME`) with SSE streaming support and offline fallback responses.

---

## Tech Stack

| Layer | Packages (`requirements.txt`) |
| :--- | :--- |
| **API & Config** | FastAPI, Uvicorn, Pydantic, `python-dotenv`, `httpx` |
| **Agent Graph** | LangGraph, `langchain-core`, `langchain-community` |
| **Retrieval & Embeddings** | `qdrant-client`, `sentence-transformers`, NumPy |
| **Tools** | SQLite (stdlib), Python compute sandbox (`tools/tool_registry.py`) |

---

## Quickstart

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the standalone self-correction demo (works offline or with vLLM/Qdrant)
python demo.py

# 3. Start the FastAPI server
uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_BASE_URL` | `http://localhost:8000/v1` | OpenAI-compatible / vLLM endpoint |
| `LLM_API_KEY` | `EMPTY` | Bearer token for the LLM server |
| `LLM_MODEL_NAME` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | Model identifier |
| `QDRANT_URL` | `:memory:` | Qdrant server URL or in-memory mode |

### API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and configured frameworks |
| `POST` | `/api/v1/query` | Runs the state graph; returns answer, retry count, latency, and trace logs |
| `POST` | `/api/v1/query/stream` | Streams execution logs and final answer tokens over SSE |
| `POST` | `/api/v1/documents/ingest` | Embeds and indexes document chunks into Qdrant / in-memory store |

---

## Project Structure

```text
autonomous_agent_rag_engine/
├── config.py                 # Env-driven Settings (LLM, Qdrant, retry limit)
├── demo.py                   # CLI demo exercising vector ingest, SQL, and retry loop
├── agents/
│   ├── state.py              # TypedDict AgentState
│   └── workflow.py           # StateGraph nodes, routing, and FallbackStateGraph
├── rag/
│   └── vector_store.py       # Qdrant client, embeddings, cosine & hybrid rerank
├── tools/
│   └── tool_registry.py      # SQLite, vector search, and Python sandbox tools
├── llm/
│   └── client.py             # OpenAI-compatible / vLLM client + offline fallback
└── server/
    └── main.py               # FastAPI REST & SSE endpoints
```

## Notes & Scope

- No offline retrieval/latency benchmark harness is currently committed; add an evaluation dataset (`recall@k`, `MRR`, live TTFT against vLLM) before publishing comparative numbers.
- `POST /api/v1/query/stream` currently completes graph execution before emitting answer words over SSE.

## License

MIT — see [LICENSE](LICENSE).
