
import json
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATABASE_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATABASE_DIR / "fibguard.db"


class StorageService:

    def __init__(self):
        DATABASE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    def connect(self):
        connection = sqlite3.connect(
            DATABASE_PATH,
            timeout=10
        )

        connection.row_factory = sqlite3.Row

        return connection

    def initialize_database(self):

        with self.connect() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response TEXT NOT NULL,
                    quality_score REAL NOT NULL,
                    status TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            connection.commit()

    def save_evaluation(
        self,
        prompt: str,
        model: str,
        response: str,
        report: dict,
        latency_ms: float
    ) -> str:

        request_id = str(uuid.uuid4())

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        with self.connect() as connection:

            connection.execute(
                """
                INSERT INTO evaluations (
                    id,
                    prompt,
                    model,
                    response,
                    quality_score,
                    status,
                    report_json,
                    latency_ms,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    prompt,
                    model,
                    response,
                    report["quality_score"],
                    report["status"],
                    json.dumps(report),
                    latency_ms,
                    created_at
                )
            )

            connection.commit()

        return request_id

    def get_evaluations(
        self,
        limit: int = 20
    ) -> list[dict]:

        with self.connect() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM evaluations
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,)
            ).fetchall()

        results = []

        for row in rows:

            item = dict(row)

            item["evaluation"] = json.loads(
                item.pop("report_json")
            )

            results.append(item)

        return results


storage_service = StorageService()
