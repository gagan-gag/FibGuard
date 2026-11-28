
import hashlib
import sqlite3
from pathlib import Path

from app.services.storage_service import DATABASE_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[4]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"

SUPPORTED_EXTENSIONS = {".txt", ".md"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024


class DocumentIngestionError(Exception):
    """Raised when a knowledge document cannot be ingested."""


class DocumentIngestionService:
    def __init__(
        self,
        knowledge_base_dir: Path = KNOWLEDGE_BASE_DIR,
        database_path: Path = DATABASE_PATH,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller "
                "than chunk_size."
            )

        self.knowledge_base_dir = Path(knowledge_base_dir).resolve()
        self.database_path = Path(database_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.initialize_database()

    def connect(self):
        connection = sqlite3.connect(
            self.database_path,
            timeout=10
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize_database(self):
        with self.connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS evidence_documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    relative_path TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS evidence_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY(document_id)
                        REFERENCES evidence_documents(document_id)
                        ON DELETE CASCADE,
                    UNIQUE(document_id, chunk_index)
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_evidence_chunks_document
                ON evidence_chunks(document_id)
            """)

            connection.commit()

    def _validate_file(self, file_path: Path) -> Path:
        resolved_path = Path(file_path).resolve()

        try:
            resolved_path.relative_to(self.knowledge_base_dir)
        except ValueError as exc:
            raise DocumentIngestionError(
                "The document must be inside the knowledge-base directory."
            ) from exc

        if not resolved_path.is_file():
            raise DocumentIngestionError(
                f"Document does not exist: {resolved_path}"
            )

        if resolved_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise DocumentIngestionError(
                "Only TXT and Markdown documents are supported."
            )

        if resolved_path.stat().st_size > MAX_FILE_SIZE_BYTES:
            raise DocumentIngestionError(
                "Document exceeds the 5 MB size limit."
            )

        return resolved_path

    def _read_document(self, file_path: Path) -> str:
        try:
            content = file_path.read_text(
                encoding="utf-8-sig"
            )
        except UnicodeDecodeError as exc:
            raise DocumentIngestionError(
                "Document must use UTF-8 encoding."
            ) from exc

        content = content.replace("\r\n", "\n")
        content = content.replace("\r", "\n")
        content = content.replace("\x00", "")
        content = "\n".join(
            line.rstrip() for line in content.splitlines()
        ).strip()

        if not content:
            raise DocumentIngestionError(
                "Document is empty."
            )

        return content

    def chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping character-based chunks."""

        text = text.strip()

        if not text:
            return []

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            if end < text_length:
                minimum_boundary = start + int(
                    self.chunk_size * 0.60
                )

                candidates = [
                    text.rfind("\n", minimum_boundary, end),
                    text.rfind(" ", minimum_boundary, end),
                ]

                boundary = max(candidates)

                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            next_start = end - self.chunk_overlap

            if next_start <= start:
                next_start = end

            start = next_start

        return chunks

    def ingest_file(self, file_path: Path) -> dict:
        file_path = self._validate_file(file_path)
        content = self._read_document(file_path)

        relative_path = file_path.relative_to(
            self.knowledge_base_dir
        ).as_posix()

        document_id = hashlib.sha256(
            relative_path.lower().encode("utf-8")
        ).hexdigest()[:24]

        content_hash = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        chunks = self.chunk_text(content)

        with self.connect() as connection:
            existing = connection.execute(
                """
                SELECT content_hash
                FROM evidence_documents
                WHERE document_id = ?
                """,
                (document_id,)
            ).fetchone()

            if existing and existing["content_hash"] == content_hash:
                return {
                    "document_id": document_id,
                    "filename": file_path.name,
                    "status": "unchanged",
                    "chunk_count": len(chunks)
                }

            connection.execute(
                """
                INSERT INTO evidence_documents (
                    document_id,
                    filename,
                    relative_path,
                    content_hash,
                    file_size,
                    chunk_count,
                    ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(document_id) DO UPDATE SET
                    filename = excluded.filename,
                    relative_path = excluded.relative_path,
                    content_hash = excluded.content_hash,
                    file_size = excluded.file_size,
                    chunk_count = excluded.chunk_count,
                    ingested_at = datetime('now')
                """,
                (
                    document_id,
                    file_path.name,
                    relative_path,
                    content_hash,
                    file_path.stat().st_size,
                    len(chunks)
                )
            )

            connection.execute(
                """
                DELETE FROM evidence_chunks
                WHERE document_id = ?
                """,
                (document_id,)
            )

            connection.executemany(
                """
                INSERT INTO evidence_chunks (
                    document_id,
                    chunk_index,
                    content
                )
                VALUES (?, ?, ?)
                """,
                [
                    (document_id, index, chunk)
                    for index, chunk in enumerate(chunks)
                ]
            )

            connection.commit()

        return {
            "document_id": document_id,
            "filename": file_path.name,
            "status": "ingested",
            "chunk_count": len(chunks)
        }

    def ingest_directory(self) -> dict:
        results = []
        errors = []

        files = sorted(
            file_path
            for file_path in self.knowledge_base_dir.rglob("*")
            if file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for file_path in files:
            try:
                results.append(self.ingest_file(file_path))
            except DocumentIngestionError as exc:
                errors.append({
                    "filename": file_path.name,
                    "error": str(exc)
                })

        return {
            "total_files": len(files),
            "successful": len(results),
            "failed": len(errors),
            "documents": results,
            "errors": errors
        }

    def list_documents(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT
                    document_id,
                    filename,
                    relative_path,
                    file_size,
                    chunk_count,
                    ingested_at
                FROM evidence_documents
                ORDER BY ingested_at DESC
            """).fetchall()

        return [dict(row) for row in rows]

    def get_chunks(self, document_id: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT chunk_id, document_id, chunk_index, content
                FROM evidence_chunks
                WHERE document_id = ?
                ORDER BY chunk_index
                """,
                (document_id,)
            ).fetchall()

        return [dict(row) for row in rows]


document_ingestion_service = DocumentIngestionService()
