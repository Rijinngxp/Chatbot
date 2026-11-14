# Multi-Agent RAG Chatbot

A domain-specific assistant: set `DOMAIN` in `backend/.env` to `healthcare` (default), `technology`, or `general` (any topic). Profiles live in `backend/app/domains.py`.

Two ways to run it, sharing the same agents, RAG and memory code in `backend/app/`:

| UI | How it runs | Use it for |
|---|---|---|
| **Streamlit** (`streamlit_app.py`) | One process: the UI calls the pipeline directly, no API server | Quick local runs and **Streamlit Community Cloud** |
| **React + FastAPI** (`frontend/` + `backend/`) | Two processes: FastAPI backend + Vite/nginx frontend | The full UI (live pipeline tracker, ingestion cards) and **Docker** deployment |

```
unsafe:            Memory → Planner → blocked
outside domain:    Memory → Planner → "I only cover <domain>"   (the Verifier declines it too if it slips through)
greeting:          Memory → Planner → Synthesizer
answer in memory:  Memory → Planner → Synthesizer          (no RAG / web / verifier)
search, web off:   Memory → Planner → RAG search → Verifier (question + chunks) → Synthesizer
search, web on:    Memory → Planner → Web search → Verifier (question + results) → Synthesizer
every answer:      → Memory save, in the background
```

| Component | Implementation |
|---|---|
| Domain | `DOMAIN` picks a profile (role, scope, out-of-scope examples, answer rules, UI suggestions) that every agent prompt is built around |
| UI | Streamlit (`streamlit_app.py`) or React (Vite) — chat, pipeline steps, **Web search** and **Memory** toggles, document upload, sources & verification |
| Planner agent | Groq LLM: sees the recalled memories and decides unsafe / out of scope / greeting / memory (the answer is already remembered) / search, and writes a standalone search query |
| RAG tool | Semantic chunking → ChromaDB (dense `bge-small` vectors) + in-memory BM25 keyword index → RRF hybrid fusion → `bge-reranker-v2-m3` cross-encoder rerank |
| Web search tool | Tavily — used instead of RAG when the UI **Web search** toggle is on |
| Verifier agent | Groq reasoning LLM (`VERIFIER_REASONING_EFFORT`): checks the question (safety, domain) and every retrieved chunk (relevance, domain, freshness, sufficiency) and keeps only the relevant ones |
| Synthesizer agent | Groq reasoning LLM (`SYNTHESIZER_REASONING_EFFORT`): thinks, then writes the final answer from the verified chunks (streamed) |
| Long-term memory | [Supermemory](https://supermemory.ai): recalls facts about the user (profile + question-matched memories) before planning, saves each answered turn afterwards |

Everything (models, temperatures, switches, chunking, top-k, reranker, ChromaDB path/host, BM25 params, Tavily depth…) is set in `backend/.env` — see `backend/.env.example`.

## Setup

```bash
cp backend/.env.example backend/.env     # add GROQ_API_KEY, TAVILY_API_KEY and (optional) SUPERMEMORY_API_KEY
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt           # Streamlit app
uv pip install --python .venv/Scripts/python.exe -r backend/requirements.txt   # FastAPI backend
```

First start downloads the embedding model (~70 MB) and the reranker (`bge-reranker-v2-m3` int8, ~570 MB) into `backend/data/models`.

### Run the Streamlit app (UI + backend in one process)

```bash
.venv/Scripts/python.exe -m streamlit run streamlit_app.py      # http://localhost:8501
```

It reads `backend/.env`. There is no separate backend to start.

### Run the React + FastAPI app

```bash
cd backend && ../.venv/Scripts/python.exe run.py    # API on http://localhost:8000, docs at /docs
cd frontend && npm install && npm run dev           # second terminal: http://localhost:5173
```

Or everything in Docker: `docker compose up -d --build` → http://localhost.

## Deploy to Streamlit Community Cloud

1. Push the repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io) → **Create app** → this repo, branch `main`, main file `streamlit_app.py`.
3. **Advanced settings**: Python **3.12**; paste your secrets in the format of `.streamlit/secrets.toml.example` (`GROQ_API_KEY`, `TAVILY_API_KEY`, `SUPERMEMORY_API_KEY`, `DOMAIN`, …). Secrets become environment variables, so any `.env` setting can be set there.
4. Deploy and share the `https://<app>.streamlit.app` link.

Notes: keep `RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"` (~90 MB) on Streamlit Cloud, since the default reranker may exceed its RAM; uploaded documents are lost when the app restarts (the disk is not persistent); the app sleeps when idle, so the first visit loads the models again. Never commit `.streamlit/secrets.toml` (it is git-ignored).

## How a request flows (`backend/app/pipeline.py`)
1. **Memory recall** (`backend/app/memory.py`): fetches what Supermemory remembers about this user — their profile, memories matching the question, and the user's own words from matching saved conversations — and gives it to the agents as "what you remember about the user". Bounded by `MEMORY_TIMEOUT`; if Supermemory is slow or down, the request continues without memory.
2. **Planner** sees those memories and decides: unsafe → blocked; greeting → **Synthesizer**; **memory** — the remembered facts already answer it ("what's my name?") → straight to the **Synthesizer**, no RAG, web or verifier; or search, with a standalone query in which personal references are resolved from memory ("weather in my city" → "Kochi weather today").
3. **Search**: the knowledge base (semantic chunks → ChromaDB + BM25 → RRF → reranker), or **Tavily** when the UI's Web search toggle is on.
4. **Verifier** checks the question against the retrieved chunks: whether it is safe and in the domain, which chunks are relevant and in the domain, and whether they're enough. Only relevant chunks continue.
5. **Synthesizer** thinks (`SYNTHESIZER_REASONING_EFFORT`), then writes the answer from those chunks, saying clearly what's missing if they weren't enough.
6. **Memory save**: the question and answer are appended (in the background) to one Supermemory document per conversation; Supermemory extracts the facts worth keeping. Blocked and out-of-domain requests are never saved. The UI's **Memory** toggle turns recall and saving off for a message.

The verifier can be turned off with `ENABLE_VERIFIER=false`; RAG with `ENABLE_RAG=false`; memory with `ENABLE_MEMORY=false` (it is also off when no `SUPERMEMORY_API_KEY` / `SUPERMEMORY_BASE_URL` is set).

### Domain (healthcare / technology / general)
With a restricted domain the assistant only handles that domain, in three layers:
1. **Planner** routes off-topic requests to `out_of_scope` and replies "I only cover <domain>" with no search. Greetings and questions about the user themselves are always allowed; a mixed question is answered for its in-domain part only.
2. **Verifier** checks the question against the domain (verdict `out_of_scope` → declined) and every retrieved document chunk or web result (`off_domain_sources` are dropped, e.g. an unrelated uploaded PDF).
3. **Synthesizer** answers as the domain specialist and follows the domain's answer rules — for healthcare: general information not diagnosis, recommend a professional, emergency signs first, doses only from the sources; for technology: code blocks, versions, security risks.

Add a domain by adding a `Domain(...)` entry to `DOMAINS` in `backend/app/domains.py`. `DOMAIN=general` restores the open, any-topic assistant.

### Memory and user identity
Each user gets an anonymous id that scopes their memory to their own Supermemory namespace: in the React UI a UUID kept in the browser's `localStorage`, in the Streamlit app one per browser session. **New chat** starts a new conversation id. This is not authentication — anyone who knows an id can read or erase that memory — so put real login in front before exposing the app publicly. In the React UI, Settings → Memory has a **Forget me** button.

### Before sharing a public link
Every visitor spends your Groq / Tavily / Supermemory quota and can upload or delete documents. Share links with people you trust, or add rate limiting and make the knowledge base read-only first.

## API endpoints (React + FastAPI version — interactive docs at http://localhost:8000/docs)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness + indexed chunk count |
| GET | `/api/config` | Pipeline switches/models from `.env` |
| POST | `/api/chat` | Full pipeline, streamed as Server-Sent Events (used by the UI) |
| POST | `/api/chat/complete` | Full pipeline, single JSON response (answer, sources, verification, stages) |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/documents` | Upload + semantic-chunk + index a file (multipart `file`) |
| DELETE | `/api/documents/{doc_id}` | Remove a document |
| GET | `/api/memory` | What is remembered about the user (`X-User-Id` header) |
| DELETE | `/api/memory` | Forget everything about the user (`X-User-Id` header) |
| POST | `/api/tools/rag` | Run hybrid search + rerank only (`{"query": "..."}`) |
| POST | `/api/tools/web` | Run Tavily search only |

Request body for both chat endpoints: `{"message": "...", "history": [{"role": "user", "content": "..."}], "web_search": false, "user_id": "<uuid>", "conversation_id": "<uuid>"}` (`user_id` / `conversation_id` are optional; without `user_id` memory is skipped). Optional `"use_memory": false` turns memory off for one message.
