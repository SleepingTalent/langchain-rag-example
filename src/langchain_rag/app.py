import tempfile
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
from langchain_core.exceptions import LangChainException

from langchain_rag.chain import build_chain
from langchain_rag.config import Settings
from langchain_rag.ingestor import ingest

settings = Settings()

st.title("LangChain RAG")


def _ping_ollama() -> bool:
    try:
        httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
        return True
    except Exception:
        return False


if not _ping_ollama():
    st.warning(
        f"Cannot reach Ollama at `{settings.ollama_base_url}`. "
        "Is Ollama running? Try: `ollama serve`"
    )

uploaded_file = st.file_uploader("Upload a document", type=["pdf", "txt"])

if uploaded_file and uploaded_file.name != st.session_state.get("loaded_file"):
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = Path(tmp.name)
    try:
        with st.spinner("Indexing..."):
            count = ingest(tmp_path, settings)
        st.session_state.loaded_file = uploaded_file.name
        st.session_state.document_ready = True
        st.success(f"Document indexed — {count} chunks stored.")
    except ValueError as e:
        st.error(str(e))
    except LangChainException as e:
        st.error(f"Indexing failed: {e}")
    except Exception as e:
        st.error(f"Cannot reach ChromaDB. Is the container running? ({e})")

if not st.session_state.get("document_ready"):
    st.info("Upload a document above to start asking questions.")
else:
    if question := st.chat_input("Ask a question about your document"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                chain = build_chain(settings)
                st.write_stream(chain.stream(question))
            except LangChainException as e:
                msg = str(e)
                if "model" in msg.lower() and ("not found" in msg.lower() or "404" in msg.lower()):
                    st.error(
                        f"Model `{settings.chat_model}` not found. "
                        f"Run: `ollama pull {settings.chat_model}`"
                    )
                elif "connect" in msg.lower() or "refused" in msg.lower():
                    st.error(
                        f"Cannot reach Ollama at `{settings.ollama_base_url}`. "
                        "Is Ollama running?"
                    )
                else:
                    st.error(f"Error: {msg}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
