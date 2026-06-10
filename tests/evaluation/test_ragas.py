"""
RAGAS evaluation suite for the LangChain RAG pipeline.

Requires the full stack to be running (docker compose up).
Run with: uv run task ragas-eval
"""

from pathlib import Path

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness  # noqa: E402

from langchain_rag.chain import build_chain
from langchain_rag.config import Settings
from langchain_rag.ingestor import ingest

SAMPLE_DOC = Path(__file__).parent.parent.parent / "samples" / "helix-data-co.txt"

# (question, ground_truth_reference)
TEST_CASES = [
    (
        "Who are the founders of Helix Data Co. and when was it founded?",
        "Helix Data Co. was founded in March 2021 by Dr. Amara Osei (CEO) and Luca Ferreira (CTO).",
    ),
    (
        "What is the monthly price of the Growth plan?",
        "The Growth plan costs £199 per month.",
    ),
    (
        "What is the API rate limit for Growth plan users?",
        "Growth plan users have an API rate limit of 1,000 requests per minute.",
    ),
    (
        "What programming languages are supported by the official Helix SDK?",
        "The official Helix SDK is available for Python and TypeScript.",
    ),
    (
        "What is the uptime SLA guarantee for Enterprise customers?",
        "Enterprise customers receive a 99.95% uptime SLA guarantee.",
    ),
    (
        "What is the API rate limit for Starter plan users?",
        "Starter plan users do not have API access.",
    ),
    (
        "How many data sources does the Starter plan allow?",
        "The Starter plan supports up to 5 data sources.",
    ),
    (
        "What encryption standards does Helix use for data at rest and in transit?",
        "Helix encrypts data at rest using AES-256 and in transit using TLS 1.3.",
    ),
]


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="module")
def ingested(settings: Settings) -> None:
    """Ingest the sample document into the running ChromaDB instance."""
    ingest(SAMPLE_DOC, settings)


@pytest.fixture(scope="module")
def retriever(settings: Settings, ingested):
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
    return vectorstore.as_retriever(search_kwargs={"k": 8})


@pytest.fixture(scope="module")
def chain(settings: Settings, ingested):
    return build_chain(settings)


@pytest.fixture(scope="module")
def judge_llm(settings: Settings):
    return LangchainLLMWrapper(
        ChatOllama(model=settings.chat_model, base_url=settings.ollama_base_url)
    )


@pytest.fixture(scope="module")
def judge_embeddings(settings: Settings):
    return LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
    )


def test_rag_evaluation(retriever, chain, judge_llm, judge_embeddings):
    samples = []
    for question, reference in TEST_CASES:
        docs = retriever.invoke(question)
        contexts = [doc.page_content for doc in docs]
        response = chain.invoke(question)
        samples.append(
            SingleTurnSample(
                user_input=question,
                retrieved_contexts=contexts,
                response=response,
                reference=reference,
            )
        )

    dataset = EvaluationDataset(samples=samples)
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(llm=judge_llm),
            AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
            ContextRecall(llm=judge_llm),
            ContextPrecision(llm=judge_llm),
        ],
    )

    scores_df = result.to_pandas()
    print("\n\n=== RAGAS Evaluation Scores ===")
    print(scores_df[["user_input", "faithfulness", "answer_relevancy", "context_recall", "context_precision"]].to_string(index=False))
    print(f"\nMean scores:\n{scores_df[['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']].mean().to_string()}")

    # Minimum thresholds — tune these as the pipeline improves
    assert scores_df["faithfulness"].mean() >= 0.3, "Faithfulness below threshold"
    assert scores_df["context_recall"].mean() >= 0.3, "Context recall below threshold"
