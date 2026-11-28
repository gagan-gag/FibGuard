
import pytest

from app.services.evidence.document_ingestion_service import (
    DocumentIngestionService,
    DocumentIngestionError,
)


@pytest.fixture
def ingestion_service(tmp_path):
    knowledge_dir = tmp_path / "knowledge_base"
    database_path = tmp_path / "test_evidence.db"

    knowledge_dir.mkdir()

    return DocumentIngestionService(
        knowledge_base_dir=knowledge_dir,
        database_path=database_path,
        chunk_size=100,
        chunk_overlap=20,
    )


def test_chunk_text_creates_chunks(ingestion_service):
    text = "This is a sample sentence. " * 20

    chunks = ingestion_service.chunk_text(text)

    assert len(chunks) > 1
    assert all(chunks)


def test_empty_text_returns_no_chunks(ingestion_service):
    assert ingestion_service.chunk_text("") == []


def test_ingest_text_document(
    ingestion_service,
    tmp_path
):
    document = (
        ingestion_service.knowledge_base_dir
        / "sample.txt"
    )

    document.write_text(
        "Canberra is the capital of Australia.",
        encoding="utf-8"
    )

    result = ingestion_service.ingest_file(document)

    assert result["status"] == "ingested"
    assert result["filename"] == "sample.txt"
    assert result["chunk_count"] >= 1


def test_duplicate_document_is_not_reingested(
    ingestion_service
):
    document = (
        ingestion_service.knowledge_base_dir
        / "sample.txt"
    )

    document.write_text(
        "The Earth revolves around the Sun.",
        encoding="utf-8"
    )

    first = ingestion_service.ingest_file(document)
    second = ingestion_service.ingest_file(document)

    assert first["status"] == "ingested"
    assert second["status"] == "unchanged"


def test_updated_document_replaces_old_chunks(
    ingestion_service
):
    document = (
        ingestion_service.knowledge_base_dir
        / "sample.txt"
    )

    document.write_text(
        "Canberra is the capital of Australia.",
        encoding="utf-8"
    )

    first = ingestion_service.ingest_file(document)

    document.write_text(
        "Canberra is the capital of Australia. "
        "Sydney is the capital of New South Wales.",
        encoding="utf-8"
    )

    second = ingestion_service.ingest_file(document)

    assert first["document_id"] == second["document_id"]
    assert second["status"] == "ingested"

    chunks = ingestion_service.get_chunks(
        second["document_id"]
    )

    combined_text = " ".join(
        chunk["content"] for chunk in chunks
    )

    assert "Sydney" in combined_text


def test_unsupported_file_is_rejected(
    ingestion_service
):
    document = (
        ingestion_service.knowledge_base_dir
        / "sample.pdf"
    )

    document.write_bytes(b"fake pdf")

    with pytest.raises(DocumentIngestionError):
        ingestion_service.ingest_file(document)


def test_external_file_is_rejected(
    ingestion_service,
    tmp_path
):
    external_file = tmp_path / "outside.txt"

    external_file.write_text(
        "This file is outside the knowledge base.",
        encoding="utf-8"
    )

    with pytest.raises(DocumentIngestionError):
        ingestion_service.ingest_file(external_file)


def test_list_documents(ingestion_service):
    document = (
        ingestion_service.knowledge_base_dir
        / "sample.txt"
    )

    document.write_text(
        "The Earth revolves around the Sun.",
        encoding="utf-8"
    )

    ingestion_service.ingest_file(document)

    documents = ingestion_service.list_documents()

    assert len(documents) == 1
    assert documents[0]["filename"] == "sample.txt"


def test_directory_ingestion(ingestion_service):
    document_one = (
        ingestion_service.knowledge_base_dir
        / "one.txt"
    )

    document_two = (
        ingestion_service.knowledge_base_dir
        / "two.md"
    )

    document_one.write_text(
        "Canberra is the capital of Australia.",
        encoding="utf-8"
    )

    document_two.write_text(
        "# Solar System\nThe Earth orbits the Sun.",
        encoding="utf-8"
    )

    result = ingestion_service.ingest_directory()

    assert result["total_files"] == 2
    assert result["successful"] == 2
    assert result["failed"] == 0
