# LangChain RAG Example

## Architecture

```mermaid
graph TD
    Browser["Browser\n:8501"]

    subgraph Docker["Docker"]
        App["streamlit\nStreamlit UI\n:8501"]
        ChromaDB["chromadb\nChromaDB\n:8000"]
        Volume[("chroma-data\nvolume")]
    end

    Host["Host Machine\nOllama\n:11434"]
    LangSmith["LangSmith\nlangsmith.com"]

    Browser -->|HTTP| App
    App -->|embed / chat API| Host
    App -->|store / query vectors| ChromaDB
    App -->|traces| LangSmith
    ChromaDB --- Volume
```

A locally-running RAG (Retrieval-Augmented Generation) pipeline built with LangChain LCEL. Upload a PDF or text file and ask questions against it — answers are streamed directly from a local LLM, grounded in your document. Every chain execution is traced end-to-end in LangSmith.

**Stack:** Python · LangChain LCEL · LangSmith · Streamlit · ChromaDB · Ollama · Docker

---

## How it works

1. You upload a `.pdf` or `.txt` file via the browser UI
2. A LangChain document loader extracts the text; `RecursiveCharacterTextSplitter` splits it into overlapping chunks
3. Each chunk is embedded using `OllamaEmbeddings` (`nomic-embed-text`) and stored in ChromaDB via the LangChain `Chroma` wrapper
4. When you ask a question, an LCEL chain runs: `retriever | prompt | ChatOllama | StrOutputParser`
5. The retriever embeds the question and fetches the top 5 most relevant chunks from ChromaDB
6. A grounded prompt is sent to the configured Ollama chat model
7. The answer streams back token-by-token into the chat UI
8. LangSmith traces the full chain execution — retrieval, prompt, LLM call, and token usage

---

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and Docker Compose
- [Ollama](https://ollama.com/) running on your host machine
- The required models pulled locally:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:8b
```

- A [LangSmith](https://smith.langchain.com/) account and API key (free) — optional, set `LANGCHAIN_TRACING_V2=false` to disable

---

## Running with Docker

### 1. Configure environment

Copy the example env file and edit as needed:

```bash
cp .env.example .env
```

The defaults work out of the box on Mac and Linux. Key variables:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama on your host machine |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model (must be pulled) |
| `CHAT_MODEL` | `llama3.2:8b` | Chat model (must be pulled) |
| `CHROMA_HOST` | `chromadb` | ChromaDB service name (leave as-is) |
| `CHROMA_PORT` | `8000` | ChromaDB port (leave as-is) |
| `LANGCHAIN_TRACING_V2` | `true` | Enable LangSmith tracing |
| `LANGCHAIN_API_KEY` | — | Your LangSmith API key |

### 2. Build and start

```bash
uv run task stack-start
```

This builds the app image and starts two containers:
- **streamlit** — the Streamlit UI on [http://localhost:8501](http://localhost:8501)
- **chromadb** — the vector store on port 8000

### 3. Use the app

Open [http://localhost:8501](http://localhost:8501) in your browser:

1. Upload a `.pdf` or `.txt` file using the file uploader
2. Wait for the "Document indexed — N chunks stored" confirmation
3. Type a question in the chat input and press Enter
4. The answer streams in, grounded in your document

### 4. Stop

```bash
uv run task stack-stop
```

To also remove the stored vector data:

```bash
docker compose down -v
```

---

## Running locally (without Docker)

Useful for development. Requires [uv](https://docs.astral.sh/uv/) and a running ChromaDB instance.

### Install dependencies

```bash
uv sync --dev
```

### Configure environment for local dev

Edit `.env` and update the Ollama URL and ChromaDB host:

```bash
OLLAMA_BASE_URL=http://localhost:11434
CHROMA_HOST=localhost
CHROMA_PORT=8000
```

### Start ChromaDB

```bash
docker run -d -p 8000:8000 chromadb/chroma:latest
```

### Start the app

```bash
uv run task dev
```

Open [http://localhost:8501](http://localhost:8501).

---

## Development

### Available tasks

```bash
uv run task stack-start  # build and start the full Docker stack
uv run task stack-stop   # stop the Docker stack
uv run task dev          # start the Streamlit app locally (no Docker)
uv run task unit-test    # run the unit test suite
uv run task test         # alias for unit-test
uv run task lint         # run ruff linter
uv run task format       # run black formatter
```

### Run tests

```bash
uv run task unit-test
```

Tests are unit tests only — no running Ollama, ChromaDB, or LangSmith required. All external calls are mocked via `pytest-mock`. LangSmith tracing is disabled automatically in tests via `conftest.py`.

### Project structure

```
src/
  langchain_rag/
    app.py          # Streamlit UI — upload, chat, error handling
    config.py       # Pydantic Settings — reads from .env
    ingestor.py     # load, split, embed, and store documents
    chain.py        # LCEL chain: retriever | prompt | llm | parser
tests/
  conftest.py       # disables LangSmith tracing for all tests
  test_config.py
  test_ingestor.py
  test_chain.py
docker-compose.yml
Dockerfile
pyproject.toml
.env.example
samples/
  helix-data-co.txt
```

---

## Testing with the sample document

A sample document is included at `samples/helix-data-co.txt`. It describes a fictional data
infrastructure company with specific facts about pricing, team members, technical specs, and
policies — details the model has never seen and cannot answer from training data alone.

This makes it a reliable way to verify that retrieval is actually working, not just the LLM
guessing.

### How to use it

1. Start the app (Docker or local — see above)
2. Upload `samples/helix-data-co.txt` via the file uploader
3. Wait for the indexed chunks confirmation
4. Ask any of the questions below

### Suggested test questions

**Fact retrieval** — tests that specific numbers are pulled correctly:

| Question | Expected answer |
|---|---|
| How much did Helix raise in their Series A? | £8.2 million |
| What is the price of the Growth plan? | £199 per month |
| How many user seats does the Starter plan include? | 2 |
| What is the Enterprise SLA uptime guarantee? | 99.95% |
| How long does Helix take to fulfil data deletion requests? | 30 days |

**Multi-fact questions** — tests that the model combines retrieved chunks:

- "What are the differences between the Starter and Growth plans?"
- "What discount is available for annual billing, and which plans does it apply to?"
- "What support response time can Enterprise customers expect?"

**Named entity retrieval** — tests that specific people and places are found:

- "Who is the CTO of Helix and where did they work before?"
- "Where did the CEO study for their PhD?"
- "Who joined Helix in June 2022 and what are they responsible for?"

**Technical detail** — tests retrieval of specific technical facts:

- "Which programming languages does the Helix API support?"
- "What encryption does Helix use for data at rest?"
- "What is the minimum interval for scheduled batch jobs?"
- "Which data sources does Helix have connectors for?"

**Out-of-scope question** — tests that the model says it doesn't know rather than hallucinating:

- "What is Helix's revenue for 2023?"

The document contains no revenue figures, so a well-grounded answer should acknowledge that
this information is not in the provided context.

---

## Swapping models

Edit `.env` and change `CHAT_MODEL` to any model you have pulled locally:

```bash
CHAT_MODEL=qwen2.5:14b   # or mistral:7b, llama3.1:8b, etc.
```

Restart the stack for the change to take effect. The embedding model (`nomic-embed-text`) should stay fixed — re-indexing is required if you change it.

---

## LangSmith tracing

With `LANGCHAIN_TRACING_V2=true` and a valid `LANGCHAIN_API_KEY` set in `.env`, every query is traced automatically. No code changes required — LangSmith activates via environment variables only.

Each trace shows:
- The retrieved chunks and their similarity scores
- The fully rendered prompt sent to the LLM
- Token-by-token streaming output
- Latency per step and total token usage

To disable tracing entirely, set `LANGCHAIN_TRACING_V2=false` in `.env`.
