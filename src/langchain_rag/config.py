from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    ollama_base_url: str = "http://host.docker.internal:11434"
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2:8b"
    chroma_host: str = "chromadb"
    chroma_port: int = 8000
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
