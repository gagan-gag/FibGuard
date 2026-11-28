import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from app.services.storage_service import DATABASE_PATH


class EvidenceRetrievalError(Exception):
    """Raised when evidence retrieval cannot be completed."""


class EvidenceRetrievalService:
    """
    Retrieves and ranks evidence chunks using BM25.

    This service performs lexical retrieval. It finds relevant passages,
    but does not determine whether a claim is factually true.
    """

    STOP_WORDS = {
        "a", "an", "and", "are", "as", "at", "be", "been",
        "but", "by", "for", "from", "has", "have", "how",
        "i", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "their", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "why",
        "with"
    }

    def __init__(
        self,
        db_path: str | Path = DATABASE_PATH,
        k1: float = 1.5,
        b: float = 0.75
    ):
        self.db_path = Path(db_path)
        self.k1 = k1
        self.b = b

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """Convert text into normalized searchable terms."""
        tokens = re.findall(r"[a-z0-9]+", text.lower())

        return [
            token for token in tokens
            if token not in cls.STOP_WORDS
        ]

    def _load_chunks(self) -> list[dict]:
        """Load evidence chunks together with their source metadata."""

        if not self.db_path.exists():
            raise EvidenceRetrievalError(
                f"Database not found: {self.db_path}"
            )

        try:
            with sqlite3.connect(self.db_path, timeout=10) as connection:
                connection.row_factory = sqlite3.Row

                rows = connection.execute("""
                    SELECT
                        c.chunk_id,
                        c.document_id,
                        c.chunk_index,
                        c.content,
                        d.filename,
                        d.relative_path
                    FROM evidence_chunks AS c
                    INNER JOIN evidence_documents AS d
                        ON c.document_id = d.document_id
                    ORDER BY c.chunk_id
                """).fetchall()

                return [dict(row) for row in rows]

        except sqlite3.Error as exc:
            raise EvidenceRetrievalError(
                f"Could not load evidence chunks: {exc}"
            ) from exc

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0
    ) -> list[dict]:
        """
        Return the top matching evidence chunks.

        Results include their source document and chunk identifiers.
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if min_score < 0:
            raise ValueError("min_score cannot be negative.")

        query_terms = self.tokenize(query)

        if not query_terms:
            return []

        chunks = self._load_chunks()

        if not chunks:
            return []

        tokenized_chunks = [
            self.tokenize(chunk["content"])
            for chunk in chunks
        ]

        total_documents = len(chunks)

        document_lengths = [
            len(tokens) for tokens in tokenized_chunks
        ]

        average_length = (
            sum(document_lengths) / total_documents
            if total_documents else 0
        )

        if average_length == 0:
            return []

        document_frequencies = Counter()

        for tokens in tokenized_chunks:
            document_frequencies.update(set(tokens))

        scored_results = []

        for chunk, tokens in zip(chunks, tokenized_chunks):
            term_frequencies = Counter(tokens)
            document_length = len(tokens)
            score = 0.0
            matched_terms = []

            for term in set(query_terms):
                frequency = term_frequencies.get(term, 0)

                if frequency == 0:
                    continue

                matched_terms.append(term)

                document_frequency = document_frequencies[term]

                inverse_document_frequency = math.log(
                    1 + (
                        total_documents - document_frequency + 0.5
                    ) / (
                        document_frequency + 0.5
                    )
                )

                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * document_length / average_length
                )

                term_score = inverse_document_frequency * (
                    frequency * (self.k1 + 1)
                ) / denominator

                score += term_score

            if score >= min_score and score > 0:
                scored_results.append({
                    **chunk,
                    "score": round(score, 6),
                    "matched_terms": sorted(matched_terms)
                })

        scored_results.sort(
            key=lambda item: (
                -item["score"],
                item["chunk_id"]
            )
        )

        return scored_results[:top_k]


evidence_retrieval_service = EvidenceRetrievalService()