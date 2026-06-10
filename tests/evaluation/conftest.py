import os
import sys
from unittest.mock import MagicMock

# ragas 0.4.3 imports from langchain_community paths removed in 0.4.x — stub them first.
sys.modules.setdefault("langchain_community.chat_models.vertexai", MagicMock())
sys.modules.setdefault("langchain_community.llms", MagicMock())

# Point at locally exposed services rather than Docker-internal hostnames.
os.environ["CHROMA_HOST"] = "localhost"
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
