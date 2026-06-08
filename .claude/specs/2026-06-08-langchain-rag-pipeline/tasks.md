# Spec Tasks

> Spec: LangChain RAG Pipeline
> Created: 2026-06-08

## Tasks

- [x] 1. Project scaffolding
  - [x] 1.1 Initialise `pyproject.toml` with all runtime dependencies (`langchain-core`, `langchain-ollama`, `langchain-chroma`, `langchain-community`, `langchain-text-splitters`, `langsmith`, `streamlit`, `pydantic-settings`, `pypdf`, `chromadb`) and dev dependencies (`pytest`, `pytest-mock`, `ruff`, `black`, `taskipy`)
  - [x] 1.2 Create package structure: `src/langchain_rag/__init__.py`, `tests/__init__.py`
  - [x] 1.3 Create `tests/conftest.py` setting `LANGCHAIN_TRACING_V2=false` as a session-scoped env var so no LangSmith calls are made during tests
  - [x] 1.4 Add taskipy commands to `pyproject.toml`: `dev`, `unit-test`, `test`, `lint`, `format`
  - [x] 1.5 Create `.env.example` documenting all env vars with defaults (`OLLAMA_BASE_URL`, `EMBED_MODEL`, `CHAT_MODEL`, `CHROMA_HOST`, `CHROMA_PORT`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`)
  - [x] 1.6 Create `.dockerignore` excluding `.venv`, `__pycache__`, `.env`, `tests/`
  - [x] 1.7 Verify `uv run task lint` passes with no errors

- [x] 2. Config module
  - [x] 2.1 Write tests for `config.py` in `tests/test_config.py` — settings load correctly from env vars; all documented defaults apply when vars are absent
  - [x] 2.2 Implement `src/langchain_rag/config.py` with Pydantic `BaseSettings` covering all env vars from `.env.example`
  - [x] 2.3 Verify all tests pass with `uv run task unit-test`

- [x] 3. Ingestor module
  - [x] 3.1 Write tests for `ingestor.py` in `tests/test_ingestor.py` — correct chunk count returned for a `.txt` and `.pdf` fixture; unsupported file type raises; empty file raises; `Chroma` and `OllamaEmbeddings` mocked via `mocker`
  - [x] 3.2 Implement `src/langchain_rag/ingestor.py` — select `PyPDFLoader` or `TextLoader` by extension, split with `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`, embed and store via `Chroma` + `OllamaEmbeddings` using `chromadb.HttpClient`, return chunk count as `int`
  - [x] 3.3 Verify all tests pass with `uv run task unit-test`

- [x] 4. LCEL chain module
  - [x] 4.1 Write tests for `chain.py` in `tests/test_chain.py` — chain builds without error; `chain.stream()` yields token strings; rendered prompt contains both context chunks and the question; `ChatOllama` and `Chroma` mocked via `mocker`
  - [x] 4.2 Implement `src/langchain_rag/chain.py` — build and return a streamable `Runnable` using LCEL: `{"context": retriever | format_docs, "question": RunnablePassthrough()} | ChatPromptTemplate | ChatOllama | StrOutputParser()`; retriever uses `search_kwargs={"k": 5}`
  - [x] 4.3 Verify all tests pass with `uv run task unit-test`

- [x] 5. Streamlit app and Docker
  - [x] 5.1 Implement `src/langchain_rag/app.py` — ping Ollama on startup and show warning banner if unreachable; file upload calls `ingest()` and displays chunk count; question input blocked with friendly message if no document uploaded; question submit calls `chain.stream()` and writes tokens as they arrive; all `LangChainException` subclasses caught and shown as plain-language messages
  - [x] 5.2 Write multi-stage `Dockerfile` using `python:3.11-slim` base image
  - [x] 5.3 Write `docker-compose.yml` with `streamlit` (port 8501) and `chromadb` (port 8000) services; Ollama reached via `host.docker.internal:11434`
  - [x] 5.4 Verify all unit tests still pass with `uv run task unit-test`
  - [x] 5.5 Verify the app starts with `docker compose up` and the Streamlit UI is reachable at `http://localhost:8501`
