
import sqlite3

import pytest

from app.services.evidence.evidence_retrieval_service import (
    EvidenceRetrievalService,
)


@pytest.fixture
def retrieval_service(tmp_path):
    db_path = tmp_path / "test_evidence.db"

    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE evidence_documents (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                ingested_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE evidence_chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (document_id)
                    REFERENCES evidence_documents(document_id)
            )
        """)

        connection.execute("""
            INSERT INTO evidence_documents (
                document_id, filename, relative_path,
                content_hash, file_size, chunk_count, ingested_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            "doc_001",
            "australia.txt",
            "australia.txt",
            "hash_001",
            500,
            3,
            "2026-11-26T10:00:00+00:00"
        ))

        sample_chunks = [
            (
                "doc_001",
                0,
                "Australia is a country located in the Southern Hemisphere."
            ),
            (
                "doc_001",
                1,
                "The capital city of Australia is Canberra."
            ),
            (
                "doc_001",
                2,
                "The Australian dollar is the official currency of Australia."
            )
        ]

        connection.executemany("""
            INSERT INTO evidence_chunks (
                document_id, chunk_index, content
            )
            VALUES (?, ?, ?)
        """, sample_chunks)

        connection.commit()

    return EvidenceRetrievalService(db_path=db_path)


def test_retrieval_returns_relevant_evidence(retrieval_service):
    results = retrieval_service.search(
        "What is the capital of Australia?"
    )

    assert len(results) > 0
    assert "Canberra" in results[0]["content"]


def test_retrieval_ranks_relevant_chunk_first(retrieval_service):
    results = retrieval_service.search(
        "Australia capital Canberra",
        top_k=3
    )

    assert results[0]["chunk_index"] == 1


def test_retrieval_returns_source_metadata(retrieval_service):
    results = retrieval_service.search(
        "Australian currency"
    )

    assert len(results) > 0
    assert results[0]["filename"] == "australia.txt"
    assert results[0]["relative_path"] == "australia.txt"
    assert results[0]["document_id"] == "doc_001"
    assert results[0]["chunk_id"] is not None


def test_retrieval_respects_top_k(retrieval_service):
    results = retrieval_service.search(
        "Australia",
        top_k=2
    )

    assert len(results) <= 2


def test_retrieval_returns_empty_for_unrelated_query(retrieval_service):
    results = retrieval_service.search(
        "quantum computing black holes"
    )

    assert results == []


def test_retrieval_handles_empty_query(retrieval_service):
    results = retrieval_service.search("   ")

    assert results == []


def test_retrieval_rejects_invalid_top_k(retrieval_service):
    with pytest.raises(ValueError):
        retrieval_service.search("Australia", top_k=0)


def test_retrieval_identifies_matched_terms(retrieval_service):
    results = retrieval_service.search(
        "Australia capital Canberra"
    )

    assert len(results) > 0
    assert "australia" in results[0]["matched_terms"]
    assert "capital" in results[0]["matched_terms"]
