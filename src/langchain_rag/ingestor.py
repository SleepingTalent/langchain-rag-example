from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_rag.config import Settings

_SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def ingest(file_path: Path, settings: Settings) -> int:
    """Load, chunk, embed, and store a document. Returns the number of chunks stored."""
    if file_path.suffix not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {file_path.suffix!r}. Only .pdf and .txt are supported."
        )

    loader = (
        PyPDFLoader(str(file_path))
        if file_path.suffix == ".pdf"
        else TextLoader(str(file_path))
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No content could be extracted from this file.")

    embeddings = OllamaEmbeddings(
        model=settings.embed_model,
        base_url=settings.ollama_base_url,
    )
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    vectorstore = Chroma(
        collection_name="docs",
        embedding_function=embeddings,
        client=client,
    )
    vectorstore.add_documents(chunks)

    return len(chunks)
