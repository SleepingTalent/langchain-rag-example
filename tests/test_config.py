import pytest

from langchain_rag.config import Settings


def test_default_ollama_base_url():
    settings = Settings()
    assert settings.ollama_base_url == "http://host.docker.internal:11434"


def test_default_embed_model():
    settings = Settings()
    assert settings.embed_model == "nomic-embed-text"


def test_default_chat_model():
    settings = Settings()
    assert settings.chat_model == "llama3.2:8b"


def test_default_chroma_host():
    settings = Settings()
    assert settings.chroma_host == "chromadb"


def test_default_chroma_port():
    settings = Settings()
    assert settings.chroma_port == 8000


def test_env_var_overrides_ollama_base_url(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    settings = Settings()
    assert settings.ollama_base_url == "http://localhost:11434"


def test_env_var_overrides_chat_model(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "mistral:7b")
    settings = Settings()
    assert settings.chat_model == "mistral:7b"


def test_env_var_overrides_chroma_port(monkeypatch):
    monkeypatch.setenv("CHROMA_PORT", "9000")
    settings = Settings()
    assert settings.chroma_port == 9000


def test_langchain_tracing_disabled_in_tests():
    """conftest sets LANGCHAIN_TRACING_V2=false — verify Settings picks it up."""
    settings = Settings()
    assert settings.langchain_tracing_v2 is False
