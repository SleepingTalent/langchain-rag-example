import pytest
from langchain_core.documents import Document

from langchain_rag.config import Settings
from langchain_rag.ingestor import ingest


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def txt_file(tmp_path):
    """~650 chars of content → 2 chunks at size=500, overlap=50."""
    content = "Hello world. " * 50
    f = tmp_path / "test.txt"
    f.write_text(content)
    return f


@pytest.fixture
def empty_txt_file(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("")
    return f


def test_ingest_txt_returns_chunk_count(txt_file, settings, mocker):
    mocker.patch("langchain_rag.ingestor.OllamaEmbeddings")
    mocker.patch("langchain_rag.ingestor.chromadb.HttpClient")
    mock_chroma = mocker.patch("langchain_rag.ingestor.Chroma")
    mock_chroma.return_value.add_documents.return_value = None

    count = ingest(txt_file, settings)

    assert count > 0
    mock_chroma.return_value.add_documents.assert_called_once()


def test_ingest_txt_chunk_count_matches_splitter(txt_file, settings, mocker):
    mocker.patch("langchain_rag.ingestor.OllamaEmbeddings")
    mocker.patch("langchain_rag.ingestor.chromadb.HttpClient")
    mock_chroma = mocker.patch("langchain_rag.ingestor.Chroma")
    mock_chroma.return_value.add_documents.return_value = None

    count = ingest(txt_file, settings)

    # 650 chars with chunk_size=500, overlap=50 → 2 chunks
    assert count == 2


def test_ingest_pdf_uses_pdf_loader(tmp_path, settings, mocker):
    pdf_file = tmp_path / "test.pdf"
    pdf_file.write_bytes(b"%PDF fake")

    mock_loader = mocker.patch("langchain_rag.ingestor.PyPDFLoader")
    mock_loader.return_value.load.return_value = [Document(page_content="A" * 600)]

    mocker.patch("langchain_rag.ingestor.OllamaEmbeddings")
    mocker.patch("langchain_rag.ingestor.chromadb.HttpClient")
    mock_chroma = mocker.patch("langchain_rag.ingestor.Chroma")
    mock_chroma.return_value.add_documents.return_value = None

    count = ingest(pdf_file, settings)

    mock_loader.assert_called_once_with(str(pdf_file))
    assert count > 0


def test_ingest_uses_chroma_with_correct_collection(txt_file, settings, mocker):
    mocker.patch("langchain_rag.ingestor.OllamaEmbeddings")
    mocker.patch("langchain_rag.ingestor.chromadb.HttpClient")
    mock_chroma = mocker.patch("langchain_rag.ingestor.Chroma")
    mock_chroma.return_value.add_documents.return_value = None

    ingest(txt_file, settings)

    call_kwargs = mock_chroma.call_args.kwargs
    assert call_kwargs["collection_name"] == "docs"


def test_ingest_unsupported_file_type_raises(tmp_path, settings):
    docx_file = tmp_path / "test.docx"
    docx_file.write_text("content")

    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest(docx_file, settings)


def test_ingest_empty_file_raises(empty_txt_file, settings, mocker):
    mocker.patch("langchain_rag.ingestor.OllamaEmbeddings")
    mocker.patch("langchain_rag.ingestor.chromadb.HttpClient")
    mocker.patch("langchain_rag.ingestor.Chroma")

    with pytest.raises(ValueError, match="No content"):
        ingest(empty_txt_file, settings)
