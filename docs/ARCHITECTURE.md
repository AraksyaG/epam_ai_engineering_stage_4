# SmartPark — System Architecture & Deployment (Stage 4)

This document describes the complete, orchestrated system: its architecture, the logic
of each agent and server, and how to set it up and deploy it.

## 1. Overview

SmartPark is a parking-reservation assistant composed of four cooperating parts,
integrated by a LangGraph workflow:

1. **RAG chatbot (agent 1)** — answers questions and collects reservation details.
2. **Administrator agent (agent 2)** — represents the human approver.
3. **MCP server** — records confirmed reservations to durable storage.
4. **Orchestrator** — a LangGraph workflow that runs a reservation through the whole
   pipeline, pausing for the human decision.

```
                       ┌───────────────────────── Data stores ─────────────────────────┐
                       │  Milvus (static KB vectors)     SQLite (dynamic + reservations)│
                       └───────▲─────────────────────────────▲───────────────▲──────────┘
                               │ retrieve                     │ prices/hours  │ lifecycle
 user ⇄ RAG chatbot (agent 1) ─┘  collect reservation ────────┘               │
        │                                                                     │
        ▼  submit                                                             │
 ┌─────────────── LangGraph orchestrator ───────────────┐                     │
 │ user_interaction → admin_approval → record_data → finalize                 │
 │        (save+notify)   (interrupt)     (MCP write)   (reply)                │
 └───────────────────────────┬──────────────▲──────────┘                     │
                             notify          │ decision                        │
                              ▼               │                                │
                    Admin REST API (FastAPI) ◀┘  ── administrator ──▶ MCP server ▶ file
```

## 2. Component logic

### 2.1 RAG chatbot (agent 1) — `graph.py`, `tools.py`, `vector_store.py`, `dynamic_db.py`
A LangGraph tool-calling agent (`query_or_respond → tools → generate`). It uses:
- **Milvus** for semantic search over static knowledge (location, rules, FAQ…).
- **SQLite** for exact dynamic data (prices, hours, live availability).
- **Guardrails** (`guardrails.py`) that redact PII from retrieved context and answers.
- A **reservation** slot-filling flow that validates name, surname, plate and period.
On submission it saves a *pending* record and escalates.

### 2.2 Administrator agent (agent 2) — `admin_agent.py`
A LangChain agent that **composes** the approval request and **interprets** the
administrator's free-text reply into a structured `approved`/`refused` decision (LLM
structured output, with a rule-based fast path and a fail-safe-refuse default).

### 2.3 Admin REST API — `admin_service.py`
A FastAPI service the administrator uses: list pending, view one, and submit a decision.
Bearer-token protected. On approval it triggers recording.

### 2.4 MCP server — `mcp_server.py`, `recorder.py`
An MCP (Model Context Protocol) server exposing a `record_reservation` tool that appends
`Name | Car Number | Reservation Period | Approval Time` to a file. Hardened with token
auth, input sanitisation, path confinement and atomic locked writes.

### 2.5 Orchestrator — `orchestrator.py`
A LangGraph `StateGraph` with nodes `user_interaction`, `admin_approval` (a real
`interrupt()` pause), `record_data`, and `finalize`. Compiled with a checkpointer so it
can pause and resume across the human decision. A conditional edge skips recording for
refused requests.

## 3. Data flow of one reservation

1. User chats with agent 1 and provides the four details.
2. `user_interaction` validates them, writes a **pending** row, and notifies the admin.
3. The graph **pauses** at `admin_approval` (`interrupt`).
4. The administrator reviews (Admin API) and submits a decision; agent 2 interprets it.
5. The graph **resumes**: on *approved* → `record_data` writes the booking via the MCP
   server; on *refused* → straight to `finalize`.
6. `finalize` returns the closing message; the user can query status any time.

## 4. Setup

```bash
poetry install
cp .env.example .env         # add Azure key/endpoint; set ADMIN_API_TOKEN, MCP_AUTH_TOKEN
# connect to the EPAM VPN (required for Azure calls)
poetry run parking-ingest    # build Milvus store + seed SQLite
```

Key environment variables (see `.env.example`): `AZURE_OPENAI_*`, `MILVUS_URI`,
`DYNAMIC_DB_URL`, `USE_PRESIDIO`, `NOTIFICATION_CHANNEL`, `ADMIN_API_TOKEN`,
`MCP_AUTH_TOKEN`, `USE_MCP`.

## 5. Running the system

```bash
poetry run parking-chat          # the customer chatbot (terminal)
poetry run parking-admin-api     # admin REST API on :8001
poetry run parking-mcp-server    # MCP server (stdio)
poetry run parking-workflow      # end-to-end orchestration demo (offline)
```

## 6. Testing & performance

```bash
poetry run pytest                          # full offline suite (LLM/Milvus mocked)
RUN_MCP_E2E=1 poetry run pytest            # also the real MCP stdio round-trip
python scripts/load_test.py --target recorder --count 300 --workers 20
python scripts/load_test.py --target workflow --count 80  --workers 8
poetry run python evaluation/evaluate.py --k 3   # RAG Recall@K / Precision / latency
```

## 7. Deployment notes

- **Vector DB:** dev uses Milvus Lite (a file). For production run the Milvus server via
  `docker-compose.yml` and set `MILVUS_URI=http://host:19530`.
- **Databases/state:** SQLite is fine for a single node; move to PostgreSQL for scale
  (SQLAlchemy makes this a connection-string change). Swap the LangGraph `MemorySaver`
  for a persistent checkpointer (e.g. `langgraph-checkpoint-postgres`) so paused
  workflows survive restarts.
- **Services:** run the Admin API under uvicorn/gunicorn behind HTTPS; keep tokens in a
  secret manager, not in `.env`.
- **CI:** GitHub Actions runs lint + the offline test suite on every push (`.github/`).
- **Scaling:** the components are decoupled (chatbot, admin API, MCP server) and can be
  deployed and scaled independently.
