# Spec Requirements Document

> Spec: LangChain RAG Pipeline
> Created: 2026-06-08
> Status: approved

## Overview

A locally-running RAG pipeline where a user uploads a document and asks questions against it via a Streamlit UI, with answers streamed from a local Ollama model through a LangChain LCEL chain grounded in the document's content and traced end-to-end via LangSmith.

## User Stories

### Upload and Query a Document

As a developer, I want to upload a PDF or text file and ask questions against it, so that I can receive streamed answers sourced directly from the document's content via a LangChain LCEL pipeline.

The user opens the Streamlit UI in their browser. They upload a `.pdf` or `.txt` file using the file uploader widget. The system selects the appropriate LangChain document loader (`PyPDFLoader` or `TextLoader`), extracts the text, splits it with `RecursiveCharacterTextSplitter` (~500 chars, 50 char overlap), embeds each chunk via `OllamaEmbeddings` (`nomic-embed-text`), and stores it in ChromaDB via the `Chroma` wrapper. The UI confirms how many chunks were indexed. The user types a question into the chat input. The LCEL chain (`retriever | prompt | ChatOllama | StrOutputParser`) retrieves the top 5 most similar chunks, builds a grounded prompt, and streams the response token-by-token. LangSmith automatically traces the full chain execution — retrieval, prompt, LLM call, and token usage — with no changes to application code.

### Understand Failures Clearly

As a developer, I want clear error messages when something goes wrong, so that I can fix the issue without reading stack traces.

If Ollama is unreachable on startup, a warning banner appears with the configured URL and the command needed to start Ollama. If the configured model has not been pulled, the error message includes the `ollama pull {model}` command. If the user asks a question before uploading a document, a friendly inline message prompts them to upload first. All LangChain exceptions are caught and surfaced as plain-language messages — no raw stack traces are shown.

## Spec Scope

1. **Document Upload** — User uploads a `.pdf` or `.txt` via Streamlit; text is loaded via LangChain document loaders, chunked with `RecursiveCharacterTextSplitter` (~500 chars, 50 char overlap), embedded via `OllamaEmbeddings`, and stored in ChromaDB via the `Chroma` wrapper.
2. **Question Answering** — User types a question; an LCEL chain retrieves the top 5 relevant chunks from ChromaDB, builds a grounded prompt via `ChatPromptTemplate`, and sends it to `ChatOllama`.
3. **Streaming Response** — The `ChatOllama` response streams token-by-token into the Streamlit UI via `chain.stream()`.
4. **LangSmith Tracing** — Full chain execution is traced automatically via `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` env vars — no application code changes required.
5. **Error Feedback** — Clear, actionable messages for: Ollama unreachable, model not pulled, unsupported file type, empty file, no document loaded, ChromaDB unavailable.
6. **Configuration** — Ollama base URL, embedding model, chat model, ChromaDB host/port, and LangSmith credentials are all configurable via `.env` with documented defaults.

## Out of Scope

- Conversation memory or multi-turn chat history
- Multi-document management or a document library UI
- Persistent chat history across container restarts
- Authentication or multi-user support
- Watched folder ingestion
- Streaming ingestion progress (chunk-by-chunk feedback)
- UI or end-to-end tests

## Expected Deliverable

1. User can upload a PDF or `.txt` file and see a confirmation with the number of chunks indexed.
2. User can type a question and receive a streamed answer grounded in the uploaded document.
3. Actionable error messages appear for all documented failure modes without exposing stack traces.
4. LangSmith UI shows a trace for each query with retrieved chunks, prompt, and token usage visible.
