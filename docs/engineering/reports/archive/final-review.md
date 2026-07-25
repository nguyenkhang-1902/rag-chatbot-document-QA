# Final Whole-Branch Code Review — rag-chatbot-simple

Date: 2026-07-21
Reviewer: automated final review (Claude)
Scope: full branch, 8 commits (`be385d5` → `79bc589`), single-branch personal RAG chatbot
(LangChain + Chroma + Ollama + FastAPI + Streamlit, Docker for app layer only).

Sources of truth: spec `2026-07-21-rag-chatbot-simple-pivot-design.md`, plan
`2026-07-21-rag-chatbot-simple-implementation.md`. Code inspected at `/tmp/rag-chatbot-simple`
(real git repo) and mirrored at `D:\Project\rag-chatbot-simple\`.

---

## 1. Spec coverage

### Architecture (spec §2 table)

| Requirement | Status | Where satisfied |
|---|---|---|
| Orchestration = LangChain (`langchain`, `langchain-community`, `langchain-ollama`) | ✅ | `requirements.txt`; consumed in `app/chain.py` (LCEL, ChatOllama), `app/ingest.py` (loaders, splitter) |
| Vector store = ChromaDB embedded, persist local `chroma_db/` | ✅ | `app/vectorstore.py` `get_vectorstore()` → `Chroma(persist_directory=settings.chroma_path)`; default `chroma_path="chroma_db"` in `app/config.py` |
| Embedding = `BAAI/bge-m3` via `HuggingFaceEmbeddings` | ✅ | `app/vectorstore.py` `get_embeddings()`; default in `config.py`; unchanged from v2 |
| LLM = Ollama, Qwen2.5 | ✅ | `app/chain.py` `get_llm()` → `ChatOllama(base_url=..., model=...)`; default `qwen2.5:7b-instruct`, README documents 3b fallback |
| UI = Streamlit | ✅ | `ui/streamlit_app.py` |
| API = FastAPI `POST /chat`, ingest as CLI (no `/ingest` route) | ✅ | `app/api.py` exposes only `/chat` + `/health`; ingest is CLI via `python -m app.ingest`. Confirmed no `/ingest` route exists |
| Packaging = docker-compose, 2 services (`api`, `ui`), Ollama NOT in compose, `OLLAMA_BASE_URL=http://host.docker.internal:11434` | ✅ | `docker-compose.yml` defines exactly `api` + `ui`, no `ollama` service; `extra_hosts: host.docker.internal:host-gateway` + env var present |

### Constraints

- **No auth / RBAC / JWT / audit log / Postgres / Qdrant** — ✅ None present anywhere in the codebase.
  No JWT/auth deps in `requirements.txt`, no DB besides embedded Chroma, no Qdrant.
- **Ollama stays on host (not containerized)** — ✅ `docker-compose.yml` has no `ollama` service;
  `api` reaches host Ollama via `OLLAMA_BASE_URL` + `extra_hosts` (Linux `host-gateway` fallback included).
  README §"Chạy lần đầu" front-loads the `ollama pull` prerequisite before `docker-compose up`.

### Directory structure (spec §3 / plan layout)

- ✅ All files present: `app/{__init__,config,vectorstore,ingest,chain,api}.py`, `ui/streamlit_app.py`,
  `data/raw/.gitkeep`, `Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml`, `requirements.txt`,
  `pyproject.toml`, `.env.example`, `.gitignore`, `README.md`, `tests/*`.
- Note (not a gap): spec §3 listed `config.py` but not `vectorstore.py`, and named tests
  `test_ingest.py` / `test_chat_api.py`. The **plan** (later source of truth) intentionally split
  `vectorstore.py` out for shared use and renamed tests. Actual code follows the plan. Consistent.

### Runtime flow / success criteria (spec §4, §7)

- ✅ End-to-end path is coherent: host ingest writes `./chroma_db`; compose mounts `./chroma_db` →
  `/data/chroma_db` and sets `CHROMA_PATH=/data/chroma_db`, so the API container reads exactly what
  ingest wrote. Same BGE-m3 embedding on both sides → same vector space. Citations returned by
  `answer()` and rendered by the UI (`*Nguồn: ...*`).
- ⚠️ **`num_ctx` not set** (spec §6 & §8 risk #2). `get_llm()` constructs `ChatOllama` with no
  `num_ctx` option, so Ollama's default (2048) applies. With `retriever_top_k=4` × `chunk_size=800`
  chars plus the prompt, the context can exceed 2048 tokens and be silently truncated — directly
  affecting answer grounding. README punts this to "adjust via Modelfile," which is acceptable for a
  personal project but the code could set it in one line. See Important finding #1.
- Streaming: spec §7 explicitly says perfect streaming is not required; `/chat` returns the full
  answer (non-streaming) with a 120s UI timeout. Acceptable per spec.

**Spec coverage verdict: fully covered, one ⚠️ (`num_ctx`) that is a documented known risk, not a scope miss.**

---

## 2. Code quality findings

### Critical — none.

### Important

1. **`num_ctx` never configured on the LLM (RAG quality risk).**
   `app/chain.py::get_llm()` → `ChatOllama(base_url=..., model=...)` with no `num_ctx`. Ollama defaults
   to 2048, which can truncate the retrieved context this app is built to inject. This is the single
   most impactful quality gap because it silently degrades the core RAG behavior. Spec flags it twice
   (§6, §8). Cheapest fix: add a `num_ctx` setting to `config.py` and pass it (e.g.
   `ChatOllama(..., num_ctx=settings.num_ctx)`), rather than relying on the user to build a custom
   Modelfile. Documented-but-unmitigated in code.

2. **Monolithic `requirements.txt` installed into BOTH images.**
   `Dockerfile.api` and `Dockerfile.ui` each `pip install -r requirements.txt` in full. The `ui` image
   only needs `streamlit` + `requests`, yet it pulls `torch` / `sentence-transformers` / `chromadb` /
   the whole LangChain stack (multiple GB, long build). The `api` image legitimately needs the heavy
   stack (it loads BGE-m3 at query time to embed the question), so full install there is correct — but
   the UI image is badly bloated. This materially hurts the spec's headline success criterion
   ("`docker-compose up` is the one command to remember"), since first `--build` is very heavy. Fix:
   split into `requirements-api.txt` / `requirements-ui.txt` (or a minimal UI requirements file).

### Minor

3. **No `.dockerignore`.** Build context is `.`, so `chroma_db/` (potentially large post-ingest),
   `data/`, `.git/`, `docs/`, `tests/`, and any local `.venv/` are all sent to the Docker daemon on
   every build. Images themselves are fine (each `COPY`s only `app/` or `ui/`), but context upload is
   slow and could balloon once the user ingests real documents. Add a `.dockerignore`.

4. **HuggingFace model cache not persisted in the `api` container.** BGE-m3 (~2GB) is downloaded at
   first `/chat` (not baked into the image, no HF cache volume mounted). Consequences: first query is
   slow and needs internet; the model is downloaded twice overall (host for ingest, container for
   query); a fresh container re-downloads. Consider mounting a volume for `~/.cache/huggingface`.

5. **`/health` endpoint exists but is unused by Compose.** `app/api.py` defines `GET /health`, but
   `docker-compose.yml` has no `healthcheck` and `ui.depends_on: [api]` waits only for container start,
   not readiness. Wiring a healthcheck + `depends_on: condition: service_healthy` would make the stack
   more robust (the UI's own try/except already prevents a hard failure, so low severity).

6. **`python-docx` is a test-only dependency shipped to prod.** App code loads `.docx` via
   `Docx2txtLoader` (`docx2txt`); `python-docx` is only used by `tests/test_ingest.py` to *create*
   fixture files. It rides along in both images. Trivial; could move to a test/dev extras group.

### Interface consistency (checked explicitly — no drift)

- `app/ingest.py` and `app/chain.py` both consume `get_vectorstore()` **with no arguments**
  (`get_vectorstore().add_documents(...)` vs `get_vectorstore().as_retriever(...)`). Signatures match
  the single definition in `vectorstore.py`; the optional `embeddings=None` param is only exercised by
  tests. No divergence between the ingest-side and inference-side consumers.
- `app/api.py` imports `answer as chain_answer` and calls `chain_answer(request.question)`, matching
  `chain.answer(question: str) -> {"answer", "sources"}` and the `ChatResponse` schema. Aligned.
- All six `Settings` fields are consumed (`chroma_path`, `chroma_collection`, `embedding_model`,
  `ollama_base_url`, `ollama_model`, `retriever_top_k`) — no dead settings.
- No unused imports or dead code found in any of the six modules.

### Env var / port consistency (checked — clean)

- `.env.example` keys (CHROMA_PATH, CHROMA_COLLECTION, EMBEDDING_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL,
  RETRIEVER_TOP_K) map 1:1 to `Settings` fields (pydantic-settings, case-insensitive). Verified by the
  passing `test_settings_env_override`.
- Compose `api` env (`OLLAMA_BASE_URL`, `CHROMA_PATH`) and `ui` env (`API_URL`) match what the code
  reads. UI `API_URL=http://api:8000` matches `os.getenv("API_URL")` in `streamlit_app.py`.
- Ports consistent across the board: api `8000` (EXPOSE / uvicorn / `8000:8000`), ui `8501`
  (EXPOSE / streamlit `--server.port` / `8501:8501`).

### YAGNI / over-build

- Nothing meaningfully over-built. Codebase is ~small and idiomatic. The only speculative bit is
  `get_vectorstore(embeddings=None)`, justified for test injection. No premature abstractions, no
  leftover v2 (auth/RBAC/audit) scaffolding.

---

## 3. Test evidence

Ran `python3 -m pytest -v` in `/tmp/rag-chatbot-simple` myself (Python 3.10.12, pytest 9.1.1).
All 20 tests collected and passed:

```
======================== 20 passed, 2 warnings in 2.17s ========================
```

Coverage spans all 7 layers: config, vectorstore, ingest, chain, api, docker-compose, streamlit_app.
Tests correctly fake embeddings/LLM/HTTP so the suite needs neither a real Ollama nor a model download.

Two warnings, both benign and pre-existing:
- Starlette/httpx TestClient deprecation (dependency-internal).
- `langchain-community` sunset notice (the plan deliberately did not migrate off it; still functional).

---

## 4. Docker sanity check (static review — no daemon available)

- **`Dockerfile.api`**: `python:3.11-slim`, installs `requirements.txt`, `COPY app/ ./app/`, runs
  `uvicorn app.api:app --host 0.0.0.0 --port 8000`, EXPOSE 8000. Copies exactly what the API needs
  (`app/` = api, chain, vectorstore, ingest, config); does not copy `ui/`. Correct.
- **`Dockerfile.ui`**: same base, `COPY ui/ ./ui/`, runs `streamlit run ui/streamlit_app.py
  --server.address=0.0.0.0 --server.port=8501`, EXPOSE 8501. `streamlit_app.py` imports only
  `os`/`requests`/`streamlit` (no `app.*`), so copying just `ui/` is sufficient. Correct.
- **`docker-compose.yml`**: exactly `api` + `ui`, no `ollama`. `api` has the host-Ollama env +
  `extra_hosts`, `CHROMA_PATH=/data/chroma_db`, and volume `./chroma_db:/data/chroma_db` (persists the
  index across restarts — satisfies spec §6 risk). `ui` has `API_URL=http://api:8000` and
  `depends_on: [api]`. Paths, ports, and env vars are internally consistent and consistent with the app
  code. No `.env` is copied into images, so containers rely on compose env + code defaults — fine
  (`OLLAMA_MODEL` defaults to `qwen2.5:7b-instruct`; user must have pulled a matching model).
- Caveats already listed as findings: no `.dockerignore` (#3), no HF cache volume (#4), no healthcheck
  (#5), UI image bloat (Important #2). None block a successful `docker build` / `up`; they affect
  build weight and first-run latency.

---

## 5. Self-review follow-up (task reports 1–8)

Read all 8 `task-N-report.md`. Self-flagged concerns and their status:

- **Task 1 — git commit blocked by `.git/index.lock` on the Windows mount; pip install timed out.**
  Resolved: the `/tmp` repo has all 8 clean commits (one per task); heavy deps were installed
  incrementally by later tasks. The D:-path git breakage is the known sandbox filesystem bug, not code.
- **Task 2 — `get_vectorstore(embeddings=None)` pragmatic optional param.** Acknowledged; benign,
  used only by tests. No action needed.
- **Task 3 — `langchain-community` deprecation warning.** Accepted by design (plan didn't require
  migration). Still functional. No action.
- **Task 6 — `ui/` has no `__init__.py` (PEP 420 namespace package); `AppTest.from_file` path quirk.**
  Both investigated and verified working (test passes, `mock.patch("ui.streamlit_app...")` works). No
  action needed.
- **Tasks 4, 5, 7, 8 — no unresolved concerns raised.**

No self-flagged concern remains open as a code defect. The only items I'd still act on
(`num_ctx`, requirements split) were **not** flagged by the implementers — they surface only at the
whole-branch level, which is exactly what this review is for.

---

## 6. Overall verdict

**READY to hand off to the user**, with two recommended (non-blocking) follow-ups.

Rationale: the branch fully satisfies the spec's architecture, scope constraints (no auth/RBAC/
Postgres/Qdrant), and the Ollama-on-host packaging model. Interfaces are consistent across files with
no drift or dead code, env vars/ports line up end-to-end, the ingest→query data path is coherent
(shared `chroma_db` volume, shared embedding model), and the full 20-test suite is genuinely green
(I ran it). Nothing is Critical.

The two Important items are quality/UX improvements, not correctness blockers:
1. Set `num_ctx` on `ChatOllama` so retrieved context isn't silently truncated at 2048 — this is the
   one change most likely to visibly improve answer quality.
2. Split `requirements.txt` so the UI image doesn't install the full ML stack — makes the headline
   `docker-compose up --build` dramatically lighter.

Both are ~small edits and could be done now or logged as first follow-ups; neither prevents the
project from running end-to-end as specified.

**Finding counts: Critical 0 · Important 2 · Minor 4.**
