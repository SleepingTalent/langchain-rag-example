import pytest
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from langchain_rag.chain import PROMPT_TEMPLATE, _format_docs, build_chain
from langchain_rag.config import Settings


@pytest.fixture
def settings():
    return Settings()


def test_format_docs_joins_page_content():
    docs = [Document(page_content="foo"), Document(page_content="bar")]
    result = _format_docs(docs)
    assert "foo" in result
    assert "bar" in result


def test_format_docs_separates_chunks_with_newlines():
    docs = [Document(page_content="A"), Document(page_content="B")]
    result = _format_docs(docs)
    assert "\n" in result


def test_prompt_template_contains_context():
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    messages = prompt.invoke({"context": "test context", "question": "test question"})
    content = messages.to_messages()[0].content
    assert "test context" in content


def test_prompt_template_contains_question():
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    messages = prompt.invoke({"context": "test context", "question": "test question"})
    content = messages.to_messages()[0].content
    assert "test question" in content


def test_build_chain_does_not_raise(settings, mocker):
    mocker.patch("langchain_rag.chain.chromadb.HttpClient")
    mocker.patch("langchain_rag.chain.OllamaEmbeddings")
    mocker.patch("langchain_rag.chain.Chroma")
    mocker.patch("langchain_rag.chain.ChatOllama")
    chain = build_chain(settings)
    assert chain is not None


def test_build_chain_uses_correct_collection(settings, mocker):
    mocker.patch("langchain_rag.chain.chromadb.HttpClient")
    mocker.patch("langchain_rag.chain.OllamaEmbeddings")
    mock_chroma = mocker.patch("langchain_rag.chain.Chroma")
    mocker.patch("langchain_rag.chain.ChatOllama")

    build_chain(settings)

    assert mock_chroma.call_args.kwargs["collection_name"] == "docs"


def test_chain_stream_yields_strings():
    """LCEL wraps callables in RunnableLambda — use a generator to properly test streaming."""

    def fake_llm(_):
        yield "The answer"
        yield " is 42"

    retriever = RunnableLambda(lambda _: [Document(page_content="context text")])
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | RunnableLambda(fake_llm)
        | StrOutputParser()
    )

    tokens = list(chain.stream("What is the answer?"))

    assert len(tokens) > 0
    assert all(isinstance(t, str) for t in tokens)
    assert "".join(tokens) == "The answer is 42"
