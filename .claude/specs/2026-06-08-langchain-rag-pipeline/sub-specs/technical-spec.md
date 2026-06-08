# Technical Specification

> For spec: LangChain RAG Pipeline

## Technical Requirements

- Python 3.11+ with `uv` as the package manager; `pyproject.toml` is the source of truth for all dependencies
- Source layout: `src/langchain_rag/` with `config.py`, `ingestor.py`, `chain.py`, `app.py`
- Tests in `tests/` mirroring source structure; run via `uv run task unit-test`

### `config.py`
Pydantic `BaseSettings` reading from `.env`:
- `OLLAMA_BASE_URL` (default: `http://host.docker.internal:11434`)
- `EMBED_MODEL` (default: `nomic-embed-text`)
- `CHAT_MODEL` (default: `llama3.2:8b`)
- `CHROMA_HOST` (default: `chromadb`)
- `CHROMA_PORT` (default: `8000`)
- `LANGCHAIN_TRACING_V2` (default: `true`)
- `LANGCHAIN_API_KEY` (required when tracing is enabled)

### `ingestor.py`
- Select `PyPDFLoader` (`.pdf`) or `TextLoader` (`.txt`) by file extension; reject all other types before loading
- Split documents with `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`
- Embed and store via `Chroma` + `OllamaEmbeddings`; use `chromadb.HttpClient` pointing at `CHROMA_HOST:CHROMA_PORT`
- Return `int` chunk count; raise if chunk count is 0 (empty file)
- Collection name: `"docs"`

### `chain.py`
- Build and return a streamable `Runnable` using LCEL:
  ```
  {"context": retriever | format_docs, "question": RunnablePassthrough()}
  | ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
  | ChatOllama(model=..., base_url=...)
  | StrOutputParser()
  ```
- Retriever: `vectorstore.as_retriever(search_kwargs={"k": 5})`
- `format_docs`: joins retrieved `Document.page_content` with double newlines
- `PROMPT_TEMPLATE`: instructs the model to answer only from the provided context

### `app.py`
- On startup: ping `OLLAMA_BASE_URL` and display a warning banner if unreachable
- File upload: call `ingest()`, display chunk count on success; catch and display errors inline
- Question input: blocked with a friendly message if no document has been uploaded
- On question submit: call `chain.stream(question)` and write tokens to Streamlit as they arrive
- Error handling: catch `LangChainException` subclasses and surface plain-language messages (no stack traces)

### Docker
- `docker-compose.yml` with two services: `streamlit` (port 8501) and `chromadb` (port 8000)
- Ollama runs on the host Mac; reached from containers via `host.docker.internal:11434`
- Multi-stage `Dockerfile` using `python:3.11-slim` base image
- `.dockerignore` excludes `.venv`, `__pycache__`, `.env`, `tests/`
- Secrets via environment variables only — no hardcoded values in Dockerfile or compose

### LangSmith
- Activated solely via env vars: `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY=<key>`
- No explicit `langsmith` imports in application code
- Disabled in tests via `LANGCHAIN_TRACING_V2=false` (no API key needed, no outbound calls)

### Testing
- Framework: `pytest` + `pytest-mock` (`mocker` fixture throughout — no `unittest.mock`)
- Mock targets: `OllamaEmbeddings.embed_documents` (returns fixed vectors), `ChatOllama.stream` (yields fixed token strings), `chromadb.HttpClient` replaced with `chromadb.Client()` (in-memory) for vector store tests
- `LANGCHAIN_TRACING_V2=false` set in test environment via `pytest.ini` or `conftest.py`

| Test file | What it covers |
|---|---|
| `tests/test_config.py` | Settings load from env vars; defaults apply when vars are absent |
| `tests/test_ingestor.py` | Chunk count returned correctly; unsupported file type raises; empty file raises; Chroma and OllamaEmbeddings mocked via `mocker` |
| `tests/test_chain.py` | LCEL chain constructed without error; `stream()` yields token strings; prompt includes context and question; `ChatOllama` and `Chroma` mocked via `mocker` |

### Taskipy Commands

```toml
[tool.taskipy.tasks]
dev       = "streamlit run src/langchain_rag/app.py"
unit-test = "pytest tests/"
test      = "uv run task unit-test"
lint      = "ruff check ."
format    = "black ."
```

## External Dependencies

- **langchain-core** — LCEL primitives, `ChatPromptTemplate`, `StrOutputParser`, `RunnablePassthrough`
  - Justification: core LangChain abstractions required for building the LCEL chain
  - Version: latest stable

- **langchain-ollama** — `ChatOllama`, `OllamaEmbeddings`
  - Justification: official LangChain integration for Ollama — replaces manual Ollama HTTP API calls
  - Version: latest stable

- **langchain-chroma** — `Chroma` vector store wrapper
  - Justification: official LangChain integration for ChromaDB — replaces manual ChromaDB client wrapper
  - Version: latest stable

- **langchain-community** — `PyPDFLoader`, `TextLoader`
  - Justification: LangChain document loaders for PDF and plain text — replaces manual text extraction
  - Version: latest stable

- **langchain-text-splitters** — `RecursiveCharacterTextSplitter`
  - Justification: LangChain text splitting — replaces manual chunking logic
  - Version: latest stable

- **langsmith** — tracing SDK
  - Justification: observability for LangChain chains; configured via env vars, no explicit imports needed
  - Version: latest stable

- **streamlit** — UI framework
  - Justification: interactive document upload and Q&A interface (same as original project)
  - Version: latest stable

- **pydantic-settings** — `BaseSettings`
  - Justification: type-safe environment variable loading for `config.py`
  - Version: latest stable

- **pypdf** — PDF parsing backend
  - Justification: required by `PyPDFLoader`
  - Version: latest stable

- **chromadb** — ChromaDB Python client
  - Justification: vector store backend; `chromadb.Client()` also used for in-memory test fixture
  - Version: latest stable

- **pytest-mock** — `mocker` fixture *(dev)*
  - Justification: cleaner mocking interface than `unittest.mock` for test isolation
  - Version: latest stable

- **ruff** — linter *(dev)*
  - Justification: fast Python linter consistent with project standards
  - Version: latest stable

- **black** — formatter *(dev)*
  - Justification: consistent code formatting via `uv run task format`
  - Version: latest stable

- **taskipy** — task runner *(dev)*
  - Justification: `uv run task unit-test` shorthand consistent with original project
  - Version: latest stable
