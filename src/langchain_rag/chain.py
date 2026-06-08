import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings

from langchain_rag.config import Settings

PROMPT_TEMPLATE = """Answer the question based only on the following context.
If the context does not contain enough information to answer, say so.

Context:
{context}

Question: {question}
"""


def _format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(settings: Settings) -> Runnable:
    """Build and return a streamable LCEL RAG chain."""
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
    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatOllama(model=settings.chat_model, base_url=settings.ollama_base_url)

    retrieval = {"context": retriever | _format_docs, "question": RunnablePassthrough()}

    return retrieval | prompt | llm | StrOutputParser()
